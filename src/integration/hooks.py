"""Integration hooks for detections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

from utils.config import get_repo_root
from utils.logging_utils import setup_logger

LOGGER = setup_logger("integration.hooks")


def handle_detection(det: Dict[str, Any]) -> None:
    """Entry point for each detection.

    det keys: ['frame_id', 'class_name', 'confidence', 'bbox', 'scenario', 'timestamp'].
    For now: log to console and append to a local JSONL file.
    """
    LOGGER.info("detection=%s", json.dumps(det, ensure_ascii=True))

    output_path = get_repo_root() / "outputs" / "detections.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(det, ensure_ascii=True) + "\n")

    # TODO: send_to_lora(det)
    # TODO: send_to_rest_api(det)


def send_to_lora(det: Dict[str, Any]) -> None:
    """Stub for LoRa integration."""
    # TODO: implement LoRa transport
    _ = det


def send_to_rest_api(det: Dict[str, Any]) -> None:
    """Stub for REST API integration."""
    # TODO: implement REST API client
    _ = det
