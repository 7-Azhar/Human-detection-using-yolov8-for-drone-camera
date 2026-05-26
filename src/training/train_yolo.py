"""YOLOv8 training wrapper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict
import time

from ultralytics import YOLO

from utils.config import load_yaml, resolve_path, get_repo_root
from utils.logging_utils import setup_logger

LOGGER = setup_logger("training.train_yolo")


def train(config_path: str, hyperparams_path: str) -> Path:
    """Train a YOLOv8 model and return the best weights path."""
    _ = load_yaml(config_path)
    hyperparams = load_yaml(hyperparams_path)

    model_name = hyperparams.get("model", "yolov8n.pt")
    epochs = int(hyperparams.get("epochs", 50))
    imgsz = int(hyperparams.get("imgsz", 640))
    batch = int(hyperparams.get("batch", 16))
    patience = int(hyperparams.get("patience", 10))
    device = hyperparams.get("device", "cpu")

    LOGGER.info("Training with model=%s epochs=%s imgsz=%s batch=%s device=%s", model_name, epochs, imgsz, batch, device)

    model = YOLO(model_name)
    results = model.train(
        data=str(resolve_path(config_path)),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        device=device,
    )

    runs_dir = get_repo_root() / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = runs_dir / f"train_metrics_{int(time.time())}.json"

    metrics: Dict[str, Any] = {
        "model": model_name,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "device": device,
    }
    if results is not None:
        metrics["results"] = getattr(results, "results_dict", None)

    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=True, indent=2)

    weights_dir = get_repo_root() / "models"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_weights = weights_dir / "best_c2a_yolov8n.pt"

    src_best = Path(model.trainer.best)
    if src_best.exists():
        best_weights.write_bytes(src_best.read_bytes())
        LOGGER.info("Saved best weights to %s", best_weights)
    else:
        LOGGER.warning("Best weights not found at %s", src_best)

    return best_weights


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on C2A dataset")
    parser.add_argument("--data", default="configs/c2a.yaml", help="Path to dataset config YAML")
    parser.add_argument("--hyperparams", default="configs/training.yaml", help="Path to training hyperparams YAML")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train(args.data, args.hyperparams)


if __name__ == "__main__":
    main()
