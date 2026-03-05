import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
import torch.nn.functional as F
from ultralytics import YOLO

# Object classes treated as weapons.
DEFAULT_WEAPON_CLASSES = {"knife", "scissors", "gun", "pistol", "rifle", "firearm"}
FIREARM_LABEL_HINTS = {"gun", "pistol", "rifle", "firearm", "handgun", "revolver", "shotgun"}
VIOLENCE_LABEL_HINTS = {"violence", "violent", "fight", "fighting", "assault"}
ACTION_VIOLENCE_HINTS = {
    "fighting",
    "punching",
    "kicking",
    "wrestling",
    "boxing",
    "karate",
    "taekwondo",
    "judo",
    "martial arts",
}
MODEL_ALIASES = {
    "yolo8n.pt": "yolov8n.pt",
}


def _resolve_model_name(model_path: str) -> str:
    return MODEL_ALIASES.get(model_path, model_path)


def _load_yolo_model(model_path: str) -> YOLO:
    resolved_model = _resolve_model_name(model_path)
    try:
        return YOLO(resolved_model)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Model file not found: '{model_path}'. "
            "Use a valid built-in model name (example: 'yolov8n.pt') "
            "or a full path to your .pt file."
        ) from exc


class WeaponDetector:
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.35):
        self.model = _load_yolo_model(model_path)
        self.confidence_threshold = confidence_threshold
        self.class_map = self.model.names

    def detect_weapons(self, frame):
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False,
            stream=False,
        )

        weapon_detections = []
        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                class_name = str(self.class_map.get(cls_id, str(cls_id))).lower()
                if class_name not in DEFAULT_WEAPON_CLASSES:
                    continue

                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()
                weapon_detections.append(
                    {
                        "class_name": class_name,
                        "confidence": conf,
                        "bbox": xyxy,
                    }
                )

        return weapon_detections


class PersonDetector:
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.30):
        self.model = _load_yolo_model(model_path)
        self.confidence_threshold = confidence_threshold
        self.class_map = self.model.names

    def detect_people(self, frame):
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False,
            stream=False,
        )

        people = []
        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                class_name = str(self.class_map.get(cls_id, str(cls_id))).lower()
                if class_name != "person":
                    continue

                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                people.append({"bbox": [x1, y1, x2, y2], "confidence": conf})

        return people


class FirearmDetector:
    def __init__(self, model_path: str, confidence_threshold: float = 0.25):
        self.model = _load_yolo_model(model_path)
        self.confidence_threshold = confidence_threshold
        self.class_map = self.model.names

    def detect_firearms(self, frame):
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            verbose=False,
            stream=False,
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                class_name = str(self.class_map.get(cls_id, str(cls_id))).lower()
                if not any(h in class_name for h in FIREARM_LABEL_HINTS):
                    continue

                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()
                detections.append(
                    {
                        "class_name": class_name,
                        "confidence": conf,
                        "bbox": xyxy,
                        "source": "firearm_model",
                    }
                )

        return detections


class ViolenceDetector:
    """
    Violence detection modes:
    1) Custom classifier model (recommended): pass --violence-model with classes like violence/non_violence.
    2) Heuristic fallback: combines person proximity + abrupt local motion.
    """

    def __init__(self, model_path: str | None = None, confidence_threshold: float = 0.40):
        self.confidence_threshold = confidence_threshold
        self.model = _load_yolo_model(model_path) if model_path else None
        self.action_model = None
        self.prev_gray = None

    def enable_action_model(self):
        if self.action_model is None:
            self.action_model = ActionViolenceDetector(self.confidence_threshold)

    def detect(self, frame, people):
        if self.model is not None:
            return self._detect_with_custom_model(frame)
        if self.action_model is not None:
            return self.action_model.detect(frame, people)
        return self._detect_with_heuristic(frame, people)

    def _detect_with_custom_model(self, frame):
        results = self.model.predict(source=frame, verbose=False, stream=False)
        events = []

        for result in results:
            probs = getattr(result, "probs", None)
            if probs is None:
                continue

            top_idx = int(probs.top1)
            top_conf = float(probs.top1conf.item())
            names = result.names if hasattr(result, "names") else self.model.names
            label = str(names.get(top_idx, str(top_idx))).lower()

            if top_conf >= self.confidence_threshold and any(k in label for k in VIOLENCE_LABEL_HINTS):
                h, w = frame.shape[:2]
                events.append(
                    {
                        "label": label,
                        "confidence": top_conf,
                        "bbox": [0, 0, w, h],
                        "source": "classifier",
                    }
                )

        return events

    def _detect_with_heuristic(self, frame, people):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        events = []

        if self.prev_gray is None:
            self.prev_gray = gray
            return events

        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                box_a = people[i]["bbox"]
                box_b = people[j]["bbox"]
                if not _are_people_close(box_a, box_b):
                    continue

                motion_a = _roi_motion(self.prev_gray, gray, box_a)
                motion_b = _roi_motion(self.prev_gray, gray, box_b)
                motion_score = max(motion_a, motion_b)

                # Balanced heuristic. Temporal consensus in api_server filters noisy one-off spikes.
                if motion_score < 32.0:
                    continue
                if min(motion_a, motion_b) < 22.0:
                    continue

                union = _union_box(box_a, box_b)
                confidence = min(0.95, motion_score / 50.0)
                events.append(
                    {
                        "label": "possible_violence",
                        "confidence": confidence,
                        "bbox": union,
                        "source": "heuristic",
                    }
                )

        self.prev_gray = gray
        return events


class SafetyMonitor:
    def __init__(
        self,
        weapon_model_path: str,
        person_model_path: str,
        weapon_conf: float,
        person_conf: float,
        firearm_model_path: str | None,
        firearm_conf: float,
        violence_model_path: str | None,
        violence_conf: float,
        violence_mode: str = "action",
    ):
        self.weapon_detector = WeaponDetector(weapon_model_path, weapon_conf)
        self.person_detector = PersonDetector(person_model_path, person_conf)
        self.firearm_detector = None
        if firearm_model_path:
            try:
                self.firearm_detector = FirearmDetector(firearm_model_path, firearm_conf)
            except FileNotFoundError as exc:
                print(f"[Warning] {exc} Firearm detector disabled.")

        if violence_model_path:
            try:
                self.violence_detector = ViolenceDetector(violence_model_path, violence_conf)
            except FileNotFoundError as exc:
                print(f"[Warning] {exc} Using heuristic violence fallback.")
                self.violence_detector = ViolenceDetector(None, violence_conf)
        else:
            self.violence_detector = ViolenceDetector(None, violence_conf)
            mode = (violence_mode or "action").strip().lower()
            if mode == "action":
                try:
                    self.violence_detector.enable_action_model()
                except Exception as exc:
                    print(f"[Warning] Action model unavailable ({exc}). Using heuristic violence fallback.")
        self.pool = ThreadPoolExecutor(max_workers=3)

    def analyze_frame(self, frame):
        weapon_future = self.pool.submit(self.weapon_detector.detect_weapons, frame)
        people_future = self.pool.submit(self.person_detector.detect_people, frame)
        firearm_future = (
            self.pool.submit(self.firearm_detector.detect_firearms, frame)
            if self.firearm_detector is not None
            else None
        )

        weapons = weapon_future.result()
        people = people_future.result()
        if firearm_future is not None:
            weapons.extend(firearm_future.result())
        violence_events = self.violence_detector.detect(frame, people)

        return {
            "weapons": weapons,
            "people": people,
            "violence_events": violence_events,
        }


def draw_detections(frame, analysis):
    weapon_count = 0
    violence_count = 0

    for det in analysis["weapons"]:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        label = f"WEAPON: {det['class_name']} {det['confidence']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        weapon_count += 1

    for person in analysis["people"]:
        x1, y1, x2, y2 = [int(v) for v in person["bbox"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1)

    for event in analysis["violence_events"]:
        x1, y1, x2, y2 = [int(v) for v in event["bbox"]]
        label = f"VIOLENCE: {event['label']} {event['confidence']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(frame, label, (x1, min(frame.shape[0] - 10, y2 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
        violence_count += 1

    status_lines = []
    if weapon_count:
        status_lines.append(f"ALERT: weapon detections={weapon_count}")
    if violence_count:
        status_lines.append(f"ALERT: violence events={violence_count}")

    for idx, text in enumerate(status_lines):
        y = 35 + idx * 32
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3, cv2.LINE_AA)

    return frame


def _are_people_close(box_a, box_b, threshold: float = 160.0):
    cax, cay = _center(box_a)
    cbx, cby = _center(box_b)
    distance = math.hypot(cax - cbx, cay - cby)
    return distance <= threshold


def _center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _roi_motion(prev_gray, gray, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = gray.shape[:2]
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))

    if x2 <= x1 or y2 <= y1:
        return 0.0

    prev_roi = prev_gray[y1:y2, x1:x2]
    curr_roi = gray[y1:y2, x1:x2]
    if prev_roi.size == 0 or curr_roi.size == 0:
        return 0.0

    diff = cv2.absdiff(prev_roi, curr_roi)
    return float(diff.mean())


def _union_box(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return [min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)]


class ActionViolenceDetector:
    """
    Pretrained realtime violence proxy via action recognition model (Kinetics-400 r3d_18).
    Uses short temporal clips and marks violence-like actions from top predictions.
    """

    def __init__(self, confidence_threshold: float, clip_len: int = 16, infer_stride: int = 4):
        from torchvision.models.video import R3D_18_Weights, r3d_18

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weights = R3D_18_Weights.KINETICS400_V1
        self.model = r3d_18(weights=self.weights).to(self.device).eval()
        self.categories = self.weights.meta["categories"]
        self.confidence_threshold = max(0.15, confidence_threshold)
        self.clip_len = clip_len
        self.infer_stride = infer_stride
        self.buffer = deque(maxlen=clip_len)
        self.frame_count = 0
        self.input_hw = (112, 112)
        self.mean = torch.tensor([0.43216, 0.394666, 0.37645], device=self.device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.22803, 0.22145, 0.216989], device=self.device).view(1, 3, 1, 1, 1)

    def detect(self, frame, people):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Normalize frame size before buffering to keep clip tensors stackable.
        resized = cv2.resize(rgb, self.input_hw, interpolation=cv2.INTER_AREA)
        frame_tensor = torch.from_numpy(resized).permute(2, 0, 1)
        if self.buffer and self.buffer[0].shape != frame_tensor.shape:
            self.buffer.clear()
        self.buffer.append(frame_tensor)
        self.frame_count += 1

        if len(self.buffer) < self.clip_len:
            return []
        if self.frame_count % self.infer_stride != 0:
            return []

        clip = torch.stack(list(self.buffer), dim=0).float() / 255.0  # [T, C, H, W]
        clip = clip.permute(1, 0, 2, 3).unsqueeze(0).to(self.device)  # [1, C, T, H, W]
        clip = F.interpolate(
            clip,
            size=(self.clip_len, self.input_hw[1], self.input_hw[0]),
            mode="trilinear",
            align_corners=False,
        )
        clip = (clip - self.mean) / self.std

        with torch.no_grad():
            probs = torch.softmax(self.model(clip)[0], dim=0)
            top_vals, top_idxs = torch.topk(probs, k=5)

        candidates = []
        for score, idx in zip(top_vals.tolist(), top_idxs.tolist()):
            label = str(self.categories[idx]).lower()
            if any(k in label for k in ACTION_VIOLENCE_HINTS):
                candidates.append((label, float(score)))

        if not candidates:
            return []

        # Person-aware guard for sports-like actions: require at least 2 people to reduce solo false positives.
        if len(people) < 2 and all("boxing" in c[0] or "wrestling" in c[0] for c in candidates):
            return []

        best_label, best_score = max(candidates, key=lambda x: x[1])
        if best_score < self.confidence_threshold:
            return []

        h, w = frame.shape[:2]
        return [
            {
                "label": f"action:{best_label}",
                "confidence": best_score,
                "bbox": [0, 0, w, h],
                "source": "action_model",
            }
        ]
