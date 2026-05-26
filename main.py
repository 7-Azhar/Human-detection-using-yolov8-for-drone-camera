"""CLI entry point for training and inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC_PATH = REPO_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from training.train_yolo import main as train_main
from inference.detect_video import main as detect_main


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Drone SAR Vision Prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train", help="Train YOLOv8 model")
    subparsers.add_parser("detect", help="Run inference on video/webcam")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args, unknown = parser.parse_known_args()

    if args.command == "train":
        train_main(unknown)
    elif args.command == "detect":
        detect_main(unknown)


if __name__ == "__main__":
    main()
