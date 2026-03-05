# Real-Time Gun, Knife, and Human Violence Detection

This project runs a webcam stream and performs **parallel safety analysis** on every frame:
- Weapon detector (gun/knife classes if model supports them)
- Optional dedicated firearm detector (recommended for gun/pistol)
- Person detector
- Violence detector:
  - Custom model (best)
  - Pretrained action model fallback (`r3d_18` Kinetics-400, default)
  - Heuristic fallback (last option)

## Website UI (Start/Stop + Recent Activities)
Run backend + web UI:
```bash
pip install -r requirements.txt
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Open:
```text
http://127.0.0.1:8000
```

UI features:
- `Start Monitoring`: opens browser camera and starts real-time detection.
- `Stop Monitoring`: stops detection loop and shuts down camera stream.
- Sidebar `Recent Activities`: stores alert entries with date/time and photo proof.
- `Analyze Uploaded Video (Violence)`: uploads a video, runs full analysis, then shows captured violence frames after completion.

## Why Gun Detection Was Missing
`yolov8n.pt` is a generic COCO model. It can detect `knife` and `scissors`, but does not reliably detect firearms. For gun detection, use a **custom weapon-trained model**.

## Setup
```bash
pip install -r requirements.txt
```

## Run (Fallback Mode)
This runs with general models and pretrained action-model violence logic:
```bash
python main.py --weapon-model yolov8n.pt --person-model yolov8n.pt --violence-mode action --camera-index 0
```

If you want old heuristic fallback:
```bash
python main.py --weapon-model yolov8n.pt --person-model yolov8n.pt --violence-mode heuristic --camera-index 0
```

## Run (Recommended for Real Accuracy)
Use custom models:
```bash
python main.py ^
  --weapon-model path/to/weapon_best.pt ^
  --firearm-model path/to/firearm_best.pt ^
  --person-model yolov8n.pt ^
  --violence-model path/to/violence_classifier.pt ^
  --camera-index 0
```

## Key Arguments
- `--weapon-model`: YOLO model for gun/knife detection.
- `--person-model`: YOLO model for person detection.
- `--firearm-model`: Optional dedicated firearm model. Highest impact for gun/pistol recall.
- `--violence-model`: Optional classifier model with labels like `violence` and `non_violence`.
- `--violence-mode`: `action` (default pretrained model) or `heuristic` when no custom violence model is provided.
- `--weapon-conf`, `--person-conf`, `--firearm-conf`, `--violence-conf`: confidence thresholds.

## Files
- `main.py`: CLI + webcam loop.
- `detector.py`: parallel inference + fusion + overlays.
- `requirements.txt`: dependencies.

## Important Limitation
Without custom trained models, accuracy is still limited by domain mismatch. The `action` fallback is generally better than heuristic but may still confuse sports/combat-like actions.
