from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from vlm_monitoring import QwenVLMAnalyzer


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone VLM smoke test without importing ultralytics.")
    parser.add_argument("--source", type=str, required=True, help="Path to an image or video file.")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Hugging Face model id or local model path.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Describe the scene briefly and mention any visible safety risks.",
        help="User prompt passed to the VLM.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/vlm_smoke_test",
        help="Directory used to store the extracted frame and JSON result.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Frame index to extract when the source is a video.",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help="Transformers device_map argument, for example 'auto' or 'cuda:0'.",
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="auto",
        help="Torch dtype name used by from_pretrained, for example 'auto', 'float16', or 'bfloat16'.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=160,
        help="Maximum number of generated tokens.",
    )
    return parser.parse_args()


def ensure_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)


def extract_frame_from_video(video_path: Path, frame_index: int, output_dir: Path) -> Path:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_index} from video: {video_path}")
    finally:
        cap.release()

    frame_path = output_dir / f"{video_path.stem}_frame_{frame_index}.jpg"
    if not cv2.imwrite(str(frame_path), frame):
        raise RuntimeError(f"Failed to save extracted frame to: {frame_path}")
    return frame_path


def resolve_image_path(source: Path, output_dir: Path, frame_index: int) -> Path:
    suffix = source.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return source
    if suffix in VIDEO_SUFFIXES:
        return extract_frame_from_video(source, frame_index, output_dir)
    raise ValueError(f"Unsupported source type: {source}. Supported image and video file extensions are required.")


def save_result(output_dir: Path, payload: dict) -> Path:
    result_path = output_dir / "result.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return result_path


def main() -> None:
    args = parse_args()
    source = Path(args.source).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    print(f"[SmokeTest] Source: {source}", flush=True)
    print(f"[SmokeTest] Output dir: {output_dir}", flush=True)
    ensure_output_dir(output_dir)

    if not source.exists():
        raise FileNotFoundError(f"Source file does not exist: {source}")

    print("[SmokeTest] Resolving image input", flush=True)
    image_path = resolve_image_path(source, output_dir, args.frame_index)
    print(f"[SmokeTest] Image used for VLM: {image_path}", flush=True)
    print(f"[SmokeTest] Initializing analyzer with model: {args.model}", flush=True)
    analyzer = QwenVLMAnalyzer(
        model_name=args.model,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
        max_new_tokens=args.max_new_tokens,
        verbose=True,
    )
    print("[SmokeTest] Starting VLM inference", flush=True)
    response = analyzer.analyze(image_path, args.prompt)
    print("[SmokeTest] Saving result JSON", flush=True)

    payload = {
        "source": str(source),
        "image_used": str(image_path),
        "model": args.model,
        "prompt": args.prompt,
        "response": response,
        "frame_index": args.frame_index,
    }
    result_path = save_result(output_dir, payload)

    print(f"Image used: {image_path}")
    print("Response:")
    print(response)
    print(f"Saved JSON: {result_path}")


if __name__ == "__main__":
    main()
