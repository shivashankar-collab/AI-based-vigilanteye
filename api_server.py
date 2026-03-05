from datetime import datetime, timezone
from pathlib import Path
import base64
import os
import tempfile

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detector import SafetyMonitor

app = FastAPI(title="Safety Monitor API", version="1.0.0")
WEB_DIR = Path(__file__).parent / "web"
app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")

monitor = SafetyMonitor(
    weapon_model_path="yolov8n.pt",
    person_model_path="yolov8n.pt",
    weapon_conf=0.35,
    person_conf=0.30,
    firearm_model_path=None,
    firearm_conf=0.25,
    violence_model_path=None,
    violence_conf=0.40,
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/")
def web_app():
    return FileResponse(WEB_DIR / "index.html")


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image payload")

    image_array = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image format")

    analysis = monitor.analyze_frame(frame)

    weapon_labels = [w["class_name"] for w in analysis["weapons"]]
    violence_labels = [v["label"] for v in analysis["violence_events"]]
    danger_labels = weapon_labels + violence_labels
    detections = []

    for weapon in analysis["weapons"]:
        detections.append(
            {
                "type": "weapon",
                "label": weapon["class_name"],
                "confidence": weapon["confidence"],
                "bbox": weapon["bbox"],
            }
        )

    for event in analysis["violence_events"]:
        detections.append(
            {
                "type": "violence",
                "label": event["label"],
                "confidence": event["confidence"],
                "bbox": event["bbox"],
            }
        )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "is_alert": len(danger_labels) > 0,
        "weapon_count": len(analysis["weapons"]),
        "violence_count": len(analysis["violence_events"]),
        "weapon_labels": weapon_labels,
        "violence_labels": violence_labels,
        "labels": danger_labels,
        "detections": detections,
        "frame_size": {"width": int(frame.shape[1]), "height": int(frame.shape[0])},
    }


def _build_time_clusters(candidates: list[dict], max_gap_seconds: float = 1.2) -> list[list[dict]]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda x: x["timestamp_sec"])
    clusters: list[list[dict]] = [[ordered[0]]]
    for item in ordered[1:]:
        if item["timestamp_sec"] - clusters[-1][-1]["timestamp_sec"] <= max_gap_seconds:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    return clusters


@app.post("/analyze-video")
async def analyze_video(
    file: UploadFile = File(...),
    sampling_fps: float = Form(default=4.0),
    min_cluster_frames: int = Form(default=2),
    min_heuristic_cluster: int = Form(default=3),
    strictness: str = Form(default="balanced"),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty video payload")

    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    try:
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Invalid video format")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        strictness = (strictness or "balanced").strip().lower()
        if strictness not in {"high_recall", "balanced", "high_precision"}:
            strictness = "balanced"

        if strictness == "high_recall":
            default_sampling = 5.0
            classifier_candidate_threshold = 0.35
            heuristic_candidate_threshold = 0.62
            default_cluster_frames = 1
            default_heuristic_cluster = 2
        elif strictness == "high_precision":
            default_sampling = 3.5
            classifier_candidate_threshold = 0.50
            heuristic_candidate_threshold = 0.84
            default_cluster_frames = 3
            default_heuristic_cluster = 4
        else:
            default_sampling = 4.5
            classifier_candidate_threshold = 0.42
            heuristic_candidate_threshold = 0.72
            default_cluster_frames = 2
            default_heuristic_cluster = 3

        if sampling_fps == 4.0:
            sampling_fps = default_sampling
        if min_cluster_frames == 2:
            min_cluster_frames = default_cluster_frames
        if min_heuristic_cluster == 3:
            min_heuristic_cluster = default_heuristic_cluster

        target_sampling = min(max(float(sampling_fps), 1.0), 8.0)
        sample_every = max(1, int(round(fps / target_sampling)))
        frame_index = 0
        analyzed_frames = 0
        max_return_frames = 12

        candidate_frames: list[dict] = []
        classifier_candidate_count = 0
        heuristic_candidate_count = 0

        # Reset temporal state before batch processing a separate uploaded video.
        monitor.violence_detector.prev_gray = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % sample_every != 0:
                frame_index += 1
                continue

            analyzed_frames += 1
            analysis = monitor.analyze_frame(frame)
            events = analysis["violence_events"]
            timestamp_sec = round(frame_index / fps, 2)

            classifier_events = [e for e in events if e.get("source") == "classifier"]
            heuristic_events = [e for e in events if e.get("source") == "heuristic"]
            max_classifier_conf = max((float(e.get("confidence", 0.0)) for e in classifier_events), default=0.0)
            max_heuristic_conf = max((float(e.get("confidence", 0.0)) for e in heuristic_events), default=0.0)

            is_classifier_candidate = max_classifier_conf >= classifier_candidate_threshold
            is_heuristic_candidate = max_heuristic_conf >= heuristic_candidate_threshold

            if is_classifier_candidate or is_heuristic_candidate:
                _, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                frame_b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
                labels = [e["label"] for e in events]

                candidate_frames.append(
                    {
                        "timestamp_sec": timestamp_sec,
                        "labels": labels,
                        "image_data_url": f"data:image/jpeg;base64,{frame_b64}",
                        "classifier_conf": max_classifier_conf,
                        "heuristic_conf": max_heuristic_conf,
                        "has_classifier": is_classifier_candidate,
                        "has_heuristic": is_heuristic_candidate,
                    }
                )
                if is_classifier_candidate:
                    classifier_candidate_count += 1
                if is_heuristic_candidate:
                    heuristic_candidate_count += 1

            frame_index += 1

        # Temporal consensus: keep only clusters that persist in nearby sampled frames.
        clusters = _build_time_clusters(candidate_frames, max_gap_seconds=1.2)
        accepted_frames: list[dict] = []
        min_cluster_frames = max(1, int(min_cluster_frames))
        min_heuristic_cluster = max(2, int(min_heuristic_cluster))

        for cluster in clusters:
            cluster_size = len(cluster)
            classifier_hits = sum(1 for f in cluster if f["has_classifier"])
            heuristic_hits = sum(1 for f in cluster if f["has_heuristic"])

            # Accept if classifier-backed cluster is persistent OR heuristic-only cluster is long enough.
            accept_cluster = (
                (classifier_hits >= 1 and cluster_size >= min_cluster_frames)
                or (classifier_hits == 0 and heuristic_hits >= min_heuristic_cluster)
            )
            if not accept_cluster:
                continue

            accepted_frames.extend(cluster)

        accepted_frames = accepted_frames[:max_return_frames]
        violence_hits = [
            {
                "timestamp_sec": f["timestamp_sec"],
                "labels": f["labels"],
                "image_data_url": f["image_data_url"],
            }
            for f in accepted_frames
        ]

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "video_total_frames": total_frames,
            "analyzed_frames": analyzed_frames,
            "violence_detected": len(violence_hits) > 0,
            "violence_frame_count": len(violence_hits),
            "violence_frames": violence_hits,
            "debug": {
                "strictness": strictness,
                "sampling_fps": target_sampling,
                "sample_every_n_frames": sample_every,
                "classifier_candidate_threshold": classifier_candidate_threshold,
                "heuristic_candidate_threshold": heuristic_candidate_threshold,
                "candidate_frames": len(candidate_frames),
                "candidate_classifier_frames": classifier_candidate_count,
                "candidate_heuristic_frames": heuristic_candidate_count,
                "accepted_clusters": len([c for c in _build_time_clusters(accepted_frames)]),
            },
        }
    finally:
        cap.release()
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
