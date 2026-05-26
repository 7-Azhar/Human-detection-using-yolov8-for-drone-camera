"""Video/webcam inference for YOLOv8."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, Iterable, Tuple

import cv2
from ultralytics import YOLO

from integration.hooks import handle_detection
from utils.config import load_yaml, resolve_path, get_repo_root
from utils.logging_utils import setup_logger

LOGGER = setup_logger("inference.detect_video")


def iter_frames(capture: cv2.VideoCapture) -> Iterable[Tuple[int, Any]]:
    frame_id = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield frame_id, frame
        frame_id += 1


def draw_box(frame, bbox_xyxy, label: str) -> None:
    x1, y1, x2, y2 = map(int, bbox_xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def run_inference(source: str, weights: str, conf: float, imgsz: int, save: bool) -> None:
    model = YOLO(weights)
    names = model.names

    output_path = None
    writer = None

    capture = cv2.VideoCapture(int(source)) if source.isdigit() else cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open source: {source}")

    for frame_id, frame in iter_frames(capture):
        results = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)
        boxes = results[0].boxes if results else []

        for box in boxes:
            class_id = int(box.cls[0])
            class_name = names.get(class_id, str(class_id))
            if class_name != "person":
                continue

            confidence = float(box.conf[0])
            bbox = box.xyxy[0].tolist()
            scenario = "unknown"
            timestamp = time.time()

            detection = {
                "frame_id": frame_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": bbox,
                "scenario": scenario,
                "timestamp": timestamp,
            }

            print(json.dumps(detection, ensure_ascii=True))
            handle_detection(detection)
            draw_box(frame, bbox, f"{class_name} {confidence:.2f}")

        if save and writer is None:
            outputs_dir = get_repo_root() / "outputs"
            outputs_dir.mkdir(parents=True, exist_ok=True)
            output_path = outputs_dir / f"annotated_{int(time.time())}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, capture.get(cv2.CAP_PROP_FPS) or 30.0, (frame.shape[1], frame.shape[0]))

        if writer is not None:
            writer.write(frame)

        cv2.imshow("YOLOv8 Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    if output_path is not None:
        LOGGER.info("Saved annotated video to %s", output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on a video or webcam")
    parser.add_argument("--source", default="0", help="Video path or webcam index")
    parser.add_argument("--config", default="configs/inference.yaml", help="Path to inference config YAML")
    parser.add_argument("--weights", default=None, help="Path to model weights")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size")
    parser.add_argument("--save", action="store_true", help="Save annotated video")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = {}
    try:
        cfg = load_yaml(args.config)
    except FileNotFoundError:
        LOGGER.warning("Config not found, using CLI defaults: %s", args.config)

    weights = args.weights or cfg.get("weights", "models/best_c2a_yolov8n.pt")
    conf = float(args.conf if args.conf is not None else cfg.get("conf", 0.5))
    imgsz = int(args.imgsz if args.imgsz is not None else cfg.get("imgsz", 640))

    run_inference(args.source, str(resolve_path(weights)), conf, imgsz, args.save)


if __name__ == "__main__":
    main()
