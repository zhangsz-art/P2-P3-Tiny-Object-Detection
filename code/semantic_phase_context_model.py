"""E3 with semantic-guided cross-scale context and final P2 calibration."""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel

from e7_body import E7Trainer


EDGE_COUNT = 16
HIDDEN = 32
ADAPTER_LR = 0.0015
ADAPTER_WEIGHT_DECAY = 0.01
ADAPTER_CLIP_NORM = 5.0


class SemanticPhaseContext(nn.Module):
    """Combine pooled pyramid context with gated P2 detail."""

    def __init__(self, channels, p3_output, p2_output, hidden=HIDDEN):
        super().__init__()
        p2_channels, p3_channels, _, _ = channels
        self.edges = nn.Parameter(torch.randn(EDGE_COUNT, hidden) * 0.05)
        self.project = nn.ModuleList(
            nn.Conv2d(channels, 16, 1) for channels in channels[1:]
        )
        self.mix = nn.Sequential(
            nn.Conv2d(48, hidden, 1),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
        )
        self.query = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.conditional_edges = nn.Linear(hidden, hidden * EDGE_COUNT)
        self.edge_update = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.p2_project = nn.Conv2d(p2_channels, hidden, 1)
        self.p2_refine = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
        )
        gate_hidden = max(16, hidden // 2)
        self.p2_gate = nn.Sequential(
            nn.Conv2d(hidden * 2, gate_hidden, 1),
            nn.SiLU(),
            nn.Conv2d(gate_hidden, 1, 1),
        )
        nn.init.zeros_(self.p2_gate[-1].weight)
        nn.init.constant_(self.p2_gate[-1].bias, -2.0)
        self.to_p5 = nn.Conv2d(hidden, channels[3], 1)
        self.to_p3 = nn.Conv2d(hidden, p3_output, 1)
        self.to_p2 = nn.Conv2d(hidden, p2_output, 1)
        for output in (self.to_p5, self.to_p3, self.to_p2):
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def forward(self, p2, p3, p4, p5):
        projected_p3, projected_p4, projected_p5 = (
            layer(value)
            for layer, value in zip(self.project, (p3, p4, p5))
        )
        context = self.mix(
            torch.cat(
                (
                    F.avg_pool2d(projected_p3, 2, 2),
                    projected_p4,
                    F.interpolate(
                        projected_p5,
                        size=projected_p4.shape[-2:],
                        mode="nearest",
                    ),
                ),
                dim=1,
            )
        )
        batch, channels, height, width = context.shape
        nodes = context.flatten(2).transpose(1, 2)
        query = F.normalize(self.query(nodes), dim=-1)
        value = self.value(nodes)
        anchors = self.edges + self.conditional_edges(
            nodes.mean(1)
        ).reshape(batch, EDGE_COUNT, channels)
        pooled = F.adaptive_avg_pool2d(
            value.transpose(1, 2).reshape(
                batch, channels, height, width
            ),
            (4, 4),
        ).flatten(2).transpose(1, 2)
        keys = F.normalize(anchors + pooled, dim=-1)
        assignment = (
            5.0 * (query @ keys.transpose(1, 2))
        ).softmax(dim=-1)
        output = assignment @ self.edge_update(pooled)
        semantic = (
            output.transpose(1, 2)
            .reshape(batch, channels, height, width)
            .to(context.dtype)
        )

        p5_delta = self.to_p5(F.avg_pool2d(semantic, 2, 2))
        p3_delta = F.interpolate(
            self.to_p3(semantic),
            size=p3.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        semantic_p2 = F.interpolate(
            semantic,
            size=p2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        detail = self.p2_refine(self.p2_project(p2))
        gate = self.p2_gate(
            torch.cat((semantic_p2, detail), dim=1)
        ).sigmoid()
        p2_delta = self.to_p2(semantic_p2 + gate * detail)
        return p5_delta, p3_delta, p2_delta


class SemanticPhaseContextDetectionModel(DetectionModel):
    """Carry the context adapter as part of the normal detection model."""

    def _predict_once(self, x, profile=False, embed=None):
        outputs = []
        durations = []
        embeddings = []
        embed = frozenset(embed) if embed else {-1}
        max_index = max(embed)
        p3_delta = None
        p2_delta = None
        for layer in self.model:
            if layer.f != -1:
                x = (
                    outputs[layer.f]
                    if isinstance(layer.f, int)
                    else [
                        x if source == -1 else outputs[source]
                        for source in layer.f
                    ]
                )
            if profile:
                self._profile_one_layer(layer, x, durations)
            x = layer(x)
            if layer.i == 9:
                p5_delta, p3_delta, p2_delta = self.context_adapter(
                    outputs[2],
                    outputs[4],
                    outputs[6],
                    x,
                )
                x = x + p5_delta
            elif layer.i == 16:
                x = x + p3_delta
            elif layer.i == 31:
                x = x + p2_delta
            outputs.append(x if layer.i in self.save else None)
            if layer.i in embed:
                embeddings.append(
                    F.adaptive_avg_pool2d(x, (1, 1))
                    .squeeze(-1)
                    .squeeze(-1)
                )
                if layer.i == max_index:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x


def install_semantic_phase_context(model):
    if not (
        type(model.model[1]).__name__ == "HaarPhaseDownsample"
        and type(model.model[3]).__name__ == "HaarPhaseDownsample"
        and type(model.model[4]).__name__ == "P2P3Exchange"
    ):
        raise ValueError(
            "Semantic phase context requires the native E3 backbone"
        )
    channels = [
        model.model[2].cv2.conv.out_channels,
        model.model[4].base.cv2.conv.out_channels,
        model.model[6].cv2.conv.out_channels,
        model.model[9].cv2.conv.out_channels,
    ]
    p3_output = model.model[16].cv2.conv.out_channels
    p2_output = model.model[31].cv2.conv.out_channels
    model.__class__ = SemanticPhaseContextDetectionModel
    model.context_adapter = SemanticPhaseContext(
        channels, p3_output, p2_output
    )
    model.save = sorted(set(model.save + [2, 9]))
    model.yaml["semantic_phase_context"] = True
    model.yaml["semantic_phase_context_channels"] = channels
    return model


class JointScheduler:
    """Advance the E3 schedule and the fixed-rate adapter schedule."""

    def __init__(self, base_scheduler, adapter_scheduler):
        self.base_scheduler = base_scheduler
        self.adapter_scheduler = adapter_scheduler

    def step(self, epoch=None):
        self.base_scheduler.step(epoch)
        self.adapter_scheduler.step(epoch)


class SemanticPhaseContextTrainer(E7Trainer):
    """Jointly train E3 and the separately optimized context adapter."""

    def _setup_scheduler(self):
        super()._setup_scheduler()
        adapter_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.adapter_optimizer,
            lr_lambda=lambda _: 1.0,
        )
        self.scheduler = JointScheduler(
            self.scheduler,
            adapter_scheduler,
        )

    def build_optimizer(
        self,
        model,
        name="auto",
        lr=0.001,
        momentum=0.9,
        decay=1e-5,
        iterations=1e5,
    ):
        optimizer = super().build_optimizer(
            model=model,
            name=name,
            lr=lr,
            momentum=momentum,
            decay=decay,
            iterations=iterations,
        )
        adapter_ids = {
            id(parameter)
            for parameter_name, parameter in model.named_parameters()
            if parameter_name.startswith("context_adapter.")
        }
        if not adapter_ids:
            raise RuntimeError(
                "Semantic phase context parameters were not found"
            )

        remaining_ids = set(adapter_ids)
        split_groups = []
        for group in optimizer.param_groups:
            regular = []
            for parameter in group["params"]:
                if id(parameter) in adapter_ids:
                    remaining_ids.discard(id(parameter))
                else:
                    regular.append(parameter)
            regular_group = dict(group)
            regular_group["params"] = regular
            split_groups.append(regular_group)

        if remaining_ids:
            raise RuntimeError(
                "Not all semantic phase context parameters were assigned"
            )
        optimizer.param_groups[:] = split_groups
        self.adapter_optimizer = torch.optim.AdamW(
            model.context_adapter.parameters(),
            lr=ADAPTER_LR,
            weight_decay=ADAPTER_WEIGHT_DECAY,
        )
        adapter_state = getattr(self, "ckpt", {}).get(
            "adapter_optimizer"
        )
        if adapter_state is not None:
            self.adapter_optimizer.load_state_dict(adapter_state)
        return optimizer

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        self.scaler.unscale_(self.adapter_optimizer)
        base_parameters = [
            parameter
            for group in self.optimizer.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        torch.nn.utils.clip_grad_norm_(base_parameters, max_norm=10.0)
        torch.nn.utils.clip_grad_norm_(
            self.model.context_adapter.parameters(),
            max_norm=ADAPTER_CLIP_NORM,
        )
        self.scaler.step(self.optimizer)
        self.scaler.step(self.adapter_optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        self.adapter_optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def save_model(self):
        saved = super().save_model()
        if not saved:
            return False
        for path in (self.last, self.best):
            if not path.is_file():
                continue
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
            checkpoint["adapter_optimizer"] = (
                self.adapter_optimizer.state_dict()
            )
            temporary = path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(path)
        return True

    def get_model(self, cfg=None, weights=None, verbose=True):
        resuming = isinstance(
            weights, SemanticPhaseContextDetectionModel
        )
        model = super().get_model(
            cfg,
            None if resuming else weights,
            verbose=False,
        )
        if not isinstance(model, SemanticPhaseContextDetectionModel):
            install_semantic_phase_context(model)
        if resuming:
            model.load_state_dict(
                weights.float().state_dict(), strict=True
            )
        if verbose:
            model.info()
        return model
