"""Validate the evidence files and compute paired contrasts for the manuscript."""

from __future__ import annotations

import argparse
import json
from itertools import product
from math import hypot, isfinite, sqrt
from pathlib import Path

import pandas as pd

MODELS = ("E0", "E1", "E2", "E3", "E4")
SEEDS = (0, 1, 2)
VIEW_SPECS = (("640", 640, False), ("1280", 1280, False), ("1280+TTA", 1280, True))
VIEWS = tuple(view for view, _, _ in VIEW_SPECS)
SPLITS = ("val", "testdev")
METRICS = ("mAP50", "mAP50_95")
METRIC_NAMES = {"mAP50": "mAP50", "mAP50_95": "mAP50–95"}
BASE_STEPS = tuple(zip(MODELS[:3], MODELS[1:4]))
ADAPTER = (("E3", "E4"),)
CUMULATIVE = (("E0", "E4"),)
INPUTS = (640, 1280)
BUCKETS = ("0-8", "8-16", "16-32", "32-64", "64-128", "128+")
TEXTURE = ("low", "middle", "high")
ERRORS = ("localization", "duplicate", "background", "fn")
T_CRITICAL_DF2 = 4.302652729696142
REFERENCE = ("YOLOv8s", "YOLOv10s")
DATA_FILES = {
    "main": "current_multi_seed_eval.csv",
    "uavdt": "current_uavdt_eval.csv",
    "size": "current_strict_size_recall.csv",
    "error": "current_strict_error_decomposition.csv",
    "texture": "current_strict_medium_texture.csv",
    "texture_protocol": "current_strict_medium_texture_protocol.json",
    "efficiency": "current_strict_efficiency.csv",
    "environment": "current_strict_efficiency_environment.json",
    "operator_profile": "current_strict_operator_profile.json",
    "audit": "current_checkpoint_audit.json",
    "initialization": "current_initialization_check.json",
}


def read_main(path: Path) -> tuple[pd.DataFrame, bool]:
    data = pd.read_csv(path)
    data["seed"] = data["seed"].astype(int)
    data["imgsz"] = data["imgsz"].astype(int)
    tta = data["tta"].astype(str).str.lower().map({"true": True, "false": False})
    if tta.isna().any():
        raise ValueError("Unexpected TTA flag")
    data["tta"] = tta
    data["view"] = [
        f"{imgsz}+TTA" if augmented else str(imgsz)
        for imgsz, augmented in zip(data["imgsz"], data["tta"])
    ]
    require_unique(data, ("model", "seed", "split", "view"))
    require_probabilities(data, METRICS)
    expected = set(product(MODELS[:4], SEEDS, SPLITS, VIEWS))
    keys = set(data[["model", "seed", "split", "view"]].itertuples(index=False, name=None))
    if expected - keys:
        raise ValueError(f"Missing baseline result rows: {sorted(expected - keys)}")
    e4_ready = set(product(("E4",), SEEDS, SPLITS, VIEWS)).issubset(keys)
    if not e4_ready:
        data = data[data["model"].ne("E4")].copy()
    return data, e4_ready


def require_unique(data: pd.DataFrame, keys: tuple[str, ...]) -> None:
    if data.duplicated(list(keys)).any():
        raise ValueError(f"Duplicate rows for {keys}")


def require_probabilities(
    data: pd.DataFrame, columns: tuple[str, ...], *, allow_na: bool = False,
) -> None:
    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="raise")
        values = data[column].dropna() if allow_na else data[column]
        if not values.between(0, 1).all():
            raise ValueError(f"Invalid probability in {column}")


def read_complete(path: Path, keys: tuple[str, ...], expected: set) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    data = pd.read_csv(path)
    require_unique(data, keys)
    actual = set(data[list(keys)].itertuples(index=False, name=None))
    if expected - actual:
        return None
    return data


def load_evidence(root: Path, *, require_final: bool = False) -> dict:
    paths = {name: root / filename for name, filename in DATA_FILES.items()}
    main, e4_ready = read_main(paths["main"])
    uavdt = read_complete(
        paths["uavdt"], ("model", "seed", "split", "imgsz"),
        set(product(MODELS, SEEDS, ("val", "test"), INPUTS)),
    )
    size = read_complete(
        paths["size"], ("model", "seed", "imgsz", "bucket"),
        set(product(MODELS, SEEDS, INPUTS, BUCKETS)),
    )
    errors = read_complete(
        paths["error"], ("model", "seed", "imgsz"),
        set(product(MODELS, SEEDS, INPUTS)),
    )
    texture = read_complete(
        paths["texture"], ("model", "seed", "imgsz", "stratum"),
        set(product(MODELS, SEEDS, INPUTS, TEXTURE)),
    )
    texture_protocol = json.loads(paths["texture_protocol"].read_text(encoding="utf-8")) if (
        texture is not None and paths["texture_protocol"].is_file()
    ) else None
    efficiency = read_complete(paths["efficiency"], ("model",), {(model,) for model in MODELS})
    environment = json.loads(paths["environment"].read_text(encoding="utf-8")) if (
        efficiency is not None and paths["environment"].is_file()
    ) else None
    operator_profile = json.loads(paths["operator_profile"].read_text(encoding="utf-8")) if (
        paths["operator_profile"].is_file()
    ) else None
    audit = json.loads(paths["audit"].read_text(encoding="utf-8")) if paths["audit"].is_file() else None
    initialization = audit["initialization"] if audit else (
        json.loads(paths["initialization"].read_text(encoding="utf-8"))
        if paths["initialization"].is_file() else None
    )
    if uavdt is not None:
        require_probabilities(uavdt, METRICS)
        require_reference_counts(uavdt, ("split",), "n_gt")
    if size is not None:
        require_probabilities(size, ("recall",), allow_na=True)
        require_reference_counts(size, ("bucket",), "ground_truth")
        expected_rate = size["matched"] / size["ground_truth"].where(size["ground_truth"].ne(0))
        if (size["recall"].sub(expected_rate).abs().gt(5.1e-7)).any() or (
            size["recall"].isna().ne(expected_rate.isna()).any()
        ):
            raise ValueError("Size recall disagrees with the raw diagnostic counts")
    if errors is not None:
        require_reference_counts(errors, (), "ground_truth")
        if not errors["tp"].add(errors["fn"]).eq(errors["ground_truth"]).all():
            raise ValueError("TP + FN must equal the number of reference boxes")
    if texture_protocol is not None:
        require_probabilities(texture, ("recall",), allow_na=True)
        require_reference_counts(texture, ("stratum",), "ground_truth")
        actual = texture.groupby("stratum")["ground_truth"].first().to_dict()
        if actual != texture_protocol["ground_truth_by_stratum"]:
            raise ValueError("Texture-stratum denominator disagrees with the reference manifest")
    if size is not None and errors is not None:
        size_sum = size.groupby(["model", "seed", "imgsz"])["matched"].sum()
        true_positives = errors.set_index(["model", "seed", "imgsz"])["tp"]
        if not size_sum.sort_index().equals(true_positives.sort_index()):
            raise ValueError("Size recall and error accounting used different matches")

    evidence = dict(
        main=main, e4_ready=e4_ready, uavdt=uavdt, size=size, error=errors,
        texture=texture, texture_protocol=texture_protocol, efficiency=efficiency,
        environment=environment, operator_profile=operator_profile, audit=audit, initialization=initialization,
    )
    missing = [
        label for label, ready in (
            ("VisDrone E4", e4_ready), ("UAVDT", uavdt is not None),
            ("size recall", size is not None), ("error decomposition", errors is not None),
            ("medium-object texture", texture_protocol is not None),
            ("efficiency", environment is not None), ("checkpoint audit", audit is not None),
        ) if not ready
    ]
    if require_final and missing:
        raise ValueError(f"Evidence still pending: {', '.join(missing)}")
    evidence["missing"] = missing
    return evidence


def require_reference_counts(data: pd.DataFrame, groups: tuple[str, ...], count: str) -> None:
    counts = data.groupby(list(groups))[count].nunique() if groups else data[count].nunique()
    unique = counts.eq(1).all() if groups else counts == 1
    if not unique or not data[count].ge(0).all():
        raise ValueError(f"Inconsistent reference denominators in {count}")


def model_values(data: pd.DataFrame, model: str, column: str) -> pd.Series:
    return data[data["model"].eq(model)].set_index("seed")[column].reindex(SEEDS)


def effect(first: pd.Series, second: pd.Series, *, scale: float = 100.0) -> dict:
    differences = [float(value * scale) for value in (second - first)]
    if len(differences) != 3 or not all(isfinite(value) for value in differences):
        return dict(n=0, delta=None, sample_sd=None, ci95=None, raw=None, holm=None, paired_values=[None] * 3)
    paired = pd.Series(differences)
    mean = float(paired.mean())
    sd = float(paired.std(ddof=1))
    p = None
    interval = None
    if sd > 1e-12:
        se = sd / sqrt(3)
        statistic = abs(mean / se)
        radius = hypot(statistic, sqrt(2))
        # Exact two-tailed Student t probability at df=2.
        p = 2 / (radius * (radius + statistic))
        interval = [mean - T_CRITICAL_DF2 * se, mean + T_CRITICAL_DF2 * se]
    return dict(n=3, delta=mean, sample_sd=sd, ci95=interval, raw=p, holm=None, paired_values=differences)


def holm(rows: list[dict]) -> None:
    # Undefined tests retain their place in the family with conservative ordering.
    ordered = sorted(rows, key=lambda row: 1.0 if row["raw"] is None else row["raw"])
    previous = 0.0
    for remaining, row in zip(range(len(rows), 0, -1), ordered):
        if row["raw"] is not None:
            previous = max(previous, min(1.0, row["raw"] * remaining))
            row["holm"] = previous


def contrasts(
    data: pd.DataFrame, *, dataset: str, split: str, family: str,
    views: tuple[str, ...], models: tuple[tuple[str, str], ...],
) -> list[dict]:
    output = []
    for view, (first, second), metric in product(views, models, METRICS):
        selected = data[data["view"].eq(view) & data["split"].eq(split)]
        output.append(
            dict(
                dataset=dataset, split=split, family=family, view=view,
                contrast=f"{second}-{first}", metric=metric,
                **effect(model_values(selected, first, metric), model_values(selected, second, metric)),
            )
        )
    holm(output)
    return output


def all_statistics(evidence: dict) -> list[dict]:
    data = evidence["main"]
    definitions = [
        ("val", "stepwise_validation_18", BASE_STEPS),
        ("testdev", "stepwise_testdev_18", BASE_STEPS),
    ]
    if evidence["e4_ready"]:
        definitions += [
            ("val", "sgpca_primary_validation_6", ADAPTER),
            ("val", "sgpca_cumulative_validation_6", CUMULATIVE),
            ("testdev", "confirmatory_testdev_12", ADAPTER + CUMULATIVE),
        ]
    result = []
    for split, family, models in definitions:
        result.extend(contrasts(data, dataset="VisDrone", split=split, family=family, views=VIEWS, models=models))
    if evidence["uavdt"] is not None:
        uavdt = evidence["uavdt"].assign(view=lambda frame: frame["imgsz"].astype(str))
        for split in ("val", "test"):
            result.extend(contrasts(
                uavdt, dataset="UAVDT", split=split, family=f"sgpca_uavdt_{split}_4",
                views=("640", "1280"), models=ADAPTER,
            ))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--require-final", action="store_true")
    args = parser.parse_args()
    evidence = load_evidence(args.data_dir, require_final=args.require_final)
    output = all_statistics(evidence)
    destination = args.out or args.data_dir / "current_stats.json"
    destination.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(output)} comparisons written. Pending: {', '.join(evidence['missing']) or 'none'}")


if __name__ == "__main__":
    main()
