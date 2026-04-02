from __future__ import annotations

import json
import re
import textwrap
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DEFAULT_SYSTEM_PROMPT = (
    "You are a safety monitoring assistant for a fixed surveillance camera. "
    "Use the current frame and the rule-based alerts as context. "
    "Be concise, focus on what is visible, and do not invent details that are not supported by the image."
)


def build_alert_prompt(events: list[str], metadata: dict[str, Any]) -> str:
    """Build a short, structured prompt for the VLM."""
    roi_points = metadata.get("roi_points") or []
    roi_summary = ", ".join(f"({int(x)}, {int(y)})" for x, y in roi_points[:8]) if roi_points else "not provided"
    near_duration = float(metadata.get("near_vehicle_duration_seconds", 0.0) or 0.0)
    max_stay = float(metadata.get("max_person_stay_seconds", 0.0) or 0.0)
    active_person_count = int(metadata.get("active_person_count", 0) or 0)
    active_vehicle_count = int(metadata.get("active_vehicle_count", 0) or 0)

    return textwrap.dedent(
        f"""
        Rule-based events: {", ".join(events)}
        Active people in ROI: {active_person_count}
        Active vehicles in ROI: {active_vehicle_count}
        Longest person stay in ROI: {max_stay:.2f} seconds
        Current near-vehicle duration: {near_duration:.2f} seconds
        ROI polygon points: {roi_summary}

        Tasks:
        1. Decide whether the alert appears visually reasonable.
        2. Describe the scene in one short sentence.
        3. Mention the immediate safety risk, if any.

        Return exactly three lines:
        Judgement: ...
        Summary: ...
        Risk: ...
        """
    ).strip()


@dataclass
class VLMAnalysisRecord:
    """A saved record of one VLM analysis call."""

    timestamp: float
    event_key: str
    image_path: str
    prompt: str
    response: str
    metadata: dict[str, Any]
    status: str = "ok"


class QwenVLMAnalyzer:
    """Lazy Qwen/Qwen2.5-VL wrapper for single-image alert analysis."""

    def __init__(
        self,
        model_name: str,
        *,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 160,
        trust_remote_code: bool = True,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        verbose: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.max_new_tokens = max_new_tokens
        self.trust_remote_code = trust_remote_code
        self.system_prompt = system_prompt
        self.verbose = verbose
        self._lock = threading.Lock()
        self._processor = None
        self._model = None
        self._torch = None
        self._pil_image = None

    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"[VLM] {message}", flush=True)

    def _resolve_dtype(self, torch_module):
        if self.torch_dtype == "auto":
            return "auto"
        if not hasattr(torch_module, self.torch_dtype):
            raise ValueError(f"Unsupported torch dtype '{self.torch_dtype}'.")
        return getattr(torch_module, self.torch_dtype)

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        with self._lock:
            if self._model is not None and self._processor is not None:
                return

            import torch
            from PIL import Image
            from transformers import AutoProcessor

            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
            except ImportError:
                from transformers import AutoModelForVision2Seq as ModelClass

            dtype = self._resolve_dtype(torch)
            self._log(f"Loading processor from '{self.model_name}'")
            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
            )
            self._log(f"Loading model from '{self.model_name}'")
            self._model = ModelClass.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=self.device_map,
                trust_remote_code=self.trust_remote_code,
            )
            self._log("Model and processor loaded")
            self._torch = torch
            self._pil_image = Image

    def _prepare_inputs(self, image_path: Path, prompt: str):
        self._load()
        assert self._processor is not None
        assert self._pil_image is not None

        image = self._pil_image.open(image_path).convert("RGB")
        full_prompt = f"{self.system_prompt}\n\n{prompt}"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": full_prompt},
                ],
            }
        ]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[text], images=[image], padding=True, return_tensors="pt")

        model_device = getattr(self._model, "device", None)
        if model_device is not None and str(model_device) != "meta":
            inputs = {k: v.to(model_device) if hasattr(v, "to") else v for k, v in inputs.items()}
        return inputs

    def analyze(self, image_path: str | Path, prompt: str) -> str:
        """Run a single-image VLM analysis and return the generated text."""
        image_path = Path(image_path)
        self._log(f"Preparing inputs for '{image_path}'")
        inputs = self._prepare_inputs(image_path, prompt)
        self._log("Generating response")
        generated_ids = self._model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        input_ids = inputs["input_ids"]
        generated_trimmed = [output_ids[len(input_row) :] for input_row, output_ids in zip(input_ids, generated_ids)]
        decoded = self._processor.batch_decode(
            generated_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        self._log("Generation complete")
        return decoded[0].strip()


class AsyncVLMAlertAnalyzer:
    """Background VLM runner for alert frames to avoid blocking the video loop."""

    def __init__(
        self,
        *,
        model_name: str,
        save_dir: str | Path,
        enabled: bool = False,
        cooldown_seconds: float = 15.0,
        max_new_tokens: int = 160,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        trust_remote_code: bool = True,
    ) -> None:
        self.enabled = enabled
        self.cooldown_seconds = cooldown_seconds
        self.save_dir = Path(save_dir)
        self.frames_dir = self.save_dir / "frames"
        self.log_path = self.save_dir / "analysis.jsonl"
        self._last_trigger_by_event: dict[str, float] = {}
        self._latest_record: VLMAnalysisRecord | None = None
        self._latest_error: str | None = None
        self._future: Future | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm-alert")
        self._state_lock = threading.Lock()
        self._analyzer = QwenVLMAnalyzer(
            model_name=model_name,
            device_map=device_map,
            torch_dtype=torch_dtype,
            max_new_tokens=max_new_tokens,
            trust_remote_code=trust_remote_code,
        )

        if self.enabled:
            self.frames_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _sanitize_event_key(events: list[str]) -> str:
        joined = "_".join(sorted(set(events)))
        clean = re.sub(r"[^A-Za-z0-9_]+", "_", joined).strip("_")
        return clean or "alert"

    def _write_record(self, record: VLMAnalysisRecord) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def _run_job(self, frame: np.ndarray, event_key: str, prompt: str, metadata: dict[str, Any], timestamp: float) -> None:
        image_name = f"{int(timestamp * 1000)}_{event_key}.jpg"
        image_path = self.frames_dir / image_name
        response = ""
        status = "ok"

        try:
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError(f"Failed to write frame to {image_path}.")
            response = self._analyzer.analyze(image_path, prompt)
        except Exception as exc:  # noqa: BLE001
            status = "error"
            response = str(exc)
            with self._state_lock:
                self._latest_error = response

        record = VLMAnalysisRecord(
            timestamp=timestamp,
            event_key=event_key,
            image_path=str(image_path),
            prompt=prompt,
            response=response,
            metadata=metadata,
            status=status,
        )
        self._write_record(record)
        with self._state_lock:
            self._latest_record = record

    def submit(self, frame: np.ndarray, events: list[str], metadata: dict[str, Any]) -> bool:
        """Schedule a background VLM analysis if the analyzer is enabled and ready."""
        if not self.enabled or not events:
            return False

        event_key = self._sanitize_event_key(events)
        timestamp = time.time()
        prompt = build_alert_prompt(events, metadata)

        with self._state_lock:
            last_trigger = self._last_trigger_by_event.get(event_key, 0.0)
            if timestamp - last_trigger < self.cooldown_seconds:
                return False
            if self._future is not None and not self._future.done():
                return False
            self._last_trigger_by_event[event_key] = timestamp
            self._future = self._executor.submit(self._run_job, frame.copy(), event_key, prompt, metadata, timestamp)
        return True

    def latest_overlay_lines(self, width: int = 64, max_lines: int = 4) -> list[str]:
        """Return recent VLM output split into short lines for on-frame rendering."""
        with self._state_lock:
            if self._latest_record is None:
                return []
            if self._latest_record.status != "ok":
                message = f"VLM error: {self._latest_record.response}"
            else:
                message = self._latest_record.response

        lines: list[str] = []
        for raw_line in message.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            wrapped = textwrap.wrap(stripped, width=width) or [stripped]
            lines.extend(wrapped)
        return lines[:max_lines]

    def shutdown(self, wait: bool = False) -> None:
        """Release the background worker."""
        self._executor.shutdown(wait=wait)
