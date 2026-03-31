# VLM Integration Notes

This project now includes an optional VLM alert layer for `test.py`.

## What it does

- Keeps the original YOLO tracking and rule-based alerts unchanged.
- Triggers a VLM only for higher-value events:
  - `person_loitering_high`
  - `near_vehicle_high_risk`
  - `vehicle_departure`
- Runs the VLM in a background thread so the video loop is not blocked.
- Saves alert frames to `runs/vlm/frames/`.
- Appends VLM outputs to `runs/vlm/analysis.jsonl`.
- Draws the latest VLM summary on the video frame.

## Default behavior

VLM is disabled by default, so local execution stays lightweight and does not try to load any multimodal model.

## Enable it on the cloud machine

Set environment variables before running `test.py`:

```bash
export ENABLE_VLM=1
export MONITOR_VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct
export MONITOR_VLM_DEVICE_MAP=auto
export MONITOR_VLM_TORCH_DTYPE=auto
export MONITOR_VLM_COOLDOWN_SECONDS=15
export MONITOR_VLM_MAX_NEW_TOKENS=160
python test.py
```

On Windows PowerShell:

```powershell
$env:ENABLE_VLM="1"
$env:MONITOR_VLM_MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
$env:MONITOR_VLM_DEVICE_MAP="auto"
$env:MONITOR_VLM_TORCH_DTYPE="auto"
$env:MONITOR_VLM_COOLDOWN_SECONDS="15"
$env:MONITOR_VLM_MAX_NEW_TOKENS="160"
python test.py
```

## Python packages to install on the cloud machine

At minimum, install the extra VLM dependencies there:

```bash
pip install transformers accelerate pillow
```

You may also need a model-specific stack depending on the exact VLM and `transformers` version available on the cloud machine.

## Files added

- `vlm_monitoring.py`: reusable VLM wrapper and async alert runner
- `test.py`: alert trigger integration

## Notes

- The implementation currently targets Qwen2.5-VL style models through `transformers`.
- If your cloud image already stores the model locally, `MONITOR_VLM_MODEL` can be a local path instead of a hub name.
- No local GPU test is required to copy these files to the cloud and continue debugging there.
