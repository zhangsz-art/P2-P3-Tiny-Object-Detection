"""Body candidate: frequency-preserving downsampling plus gated P2->P3 exchange."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import Conv


class ConvBNAct(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=None, d=1, g=1):
        super().__init__()
        if p is None:
            p = ((k - 1) * d) // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def haar_split(x):
    b, c, h, w = x.shape
    phase = F.pixel_unshuffle(x, 2).reshape(b, c, 4, h // 2, w // 2)
    ll = (phase[:, :, 0] + phase[:, :, 1] + phase[:, :, 2] + phase[:, :, 3]) * 0.5
    lh = (phase[:, :, 0] + phase[:, :, 1] - phase[:, :, 2] - phase[:, :, 3]) * 0.5
    hl = (phase[:, :, 0] - phase[:, :, 1] + phase[:, :, 2] - phase[:, :, 3]) * 0.5
    hh = (phase[:, :, 0] - phase[:, :, 1] - phase[:, :, 2] + phase[:, :, 3]) * 0.5
    return ll, torch.cat((lh, hl, hh), dim=1)


class HaarPhaseDownsample(nn.Module):
    def __init__(self, source):
        super().__init__()
        if not isinstance(source, Conv):
            raise ValueError("E7 expects an unfused Ultralytics Conv source")
        conv = source.conv
        if conv.stride != (2, 2) or conv.kernel_size != (3, 3) or conv.groups != 1:
            raise ValueError(f"E7 expects a 3x3 stride-2 Conv, got {conv}")
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.main = deepcopy(source)
        self.low = ConvBNAct(self.in_channels, self.out_channels, k=1, p=0)
        self.high = ConvBNAct(self.in_channels * 3, self.out_channels, k=1, p=0)
        self.context = ConvBNAct(self.out_channels, self.out_channels, k=3, d=2, g=self.out_channels)
        hidden = max(16, self.out_channels // 4)
        self.router = nn.Sequential(
            ConvBNAct(self.out_channels * 3, hidden, k=1, p=0),
            nn.Conv2d(hidden, 1, 1, bias=True),
        )
        self.delta = nn.Conv2d(self.out_channels * 3, self.out_channels, 1, bias=False)
        nn.init.zeros_(self.delta.weight)
        nn.init.constant_(self.router[-1].bias, -2.0)

    def forward(self, x):
        base = self.main(x)
        low_phase, high_phase = haar_split(x)
        low = self.low(low_phase)
        high = self.high(high_phase)
        context = self.context(base)
        gate = self.router(torch.cat((base, low, high), dim=1)).sigmoid()
        delta = self.delta(torch.cat((low, high, context), dim=1))
        return base + gate * delta


class P2P3Exchange(nn.Module):
    """Inject gated P2 information before the deep P3 stage while preserving E2 at init."""

    def __init__(self, source, p2_channels):
        super().__init__()
        if not hasattr(source, "cv1") or not hasattr(source, "cv2"):
            raise ValueError("E7 expects a C3k2-like layer4 source")
        p3_channels = source.cv1.conv.in_channels
        out_channels = source.cv2.conv.out_channels
        self.base = deepcopy(source)
        self.p2_align = ConvBNAct(p2_channels, p3_channels, k=3, s=2)
        self.p2_context = ConvBNAct(p3_channels, p3_channels, k=3, d=2, g=p3_channels)
        self.mix = ConvBNAct(p3_channels * 2, p3_channels, k=1, p=0)
        hidden = max(16, p3_channels // 4)
        self.gate = nn.Sequential(
            ConvBNAct(p3_channels * 2, hidden, k=1, p=0),
            nn.Conv2d(hidden, 1, 1, bias=True),
        )
        self.delta = nn.Conv2d(p3_channels, out_channels, 1, bias=False)
        nn.init.zeros_(self.delta.weight)
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def forward(self, xs):
        if not isinstance(xs, (list, tuple)) or len(xs) != 2:
            raise ValueError(f"P2P3Exchange expects [P3, P2], got {type(xs)}")
        p3, p2 = xs
        base = self.base(p3)
        p2 = self.p2_context(self.p2_align(p2))
        mixed = self.mix(torch.cat((p3, p2), dim=1))
        gate = self.gate(torch.cat((p3, p2), dim=1)).sigmoid()
        return base + gate * self.delta(mixed)


def install_body_candidate(model):
    for index in (1, 3):
        source = model.model[index]
        replacement = HaarPhaseDownsample(source)
        replacement.i, replacement.f = source.i, source.f
        replacement.type = "e7_body.HaarPhaseDownsample"
        replacement.np = sum(p.numel() for p in replacement.parameters())
        model.model[index] = replacement
    source = model.model[4]
    replacement = P2P3Exchange(source, p2_channels=model.model[2].cv2.conv.out_channels)
    replacement.i, replacement.f = source.i, [-1, 2]
    replacement.type = "e7_body.P2P3Exchange"
    replacement.np = sum(p.numel() for p in replacement.parameters())
    model.model[4] = replacement
    model.save = sorted(set(model.save + [2]))
    model.yaml["e7_body_candidate"] = True
    return model


class E7Trainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        resuming_e7 = (
            isinstance(weights, nn.Module)
            and isinstance(weights.model[1], HaarPhaseDownsample)
            and isinstance(weights.model[3], HaarPhaseDownsample)
            and isinstance(weights.model[4], P2P3Exchange)
        )
        model = super().get_model(cfg, None if resuming_e7 else weights, verbose=False)
        if not (
            isinstance(model.model[1], HaarPhaseDownsample)
            and isinstance(model.model[3], HaarPhaseDownsample)
            and isinstance(model.model[4], P2P3Exchange)
        ):
            install_body_candidate(model)
        if resuming_e7:
            model.load_state_dict(weights.float().state_dict(), strict=True)
        if verbose:
            model.info()
        return model
