import argparse
import cv2

from detector import SafetyMonitor, draw_detections


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time gun/knife/violence monitoring from webcam feed"
    )
    parser.add_argument(
        "--weapon-model",
        "--model",
        dest="weapon_model",
        default="yolov8n.pt",
        help="Weapon detector model path. For firearm detection, use a custom weapon-trained model.",
    )
    parser.add_argument(
        "--person-model",
        default="yolov8n.pt",
        help="Person detector model path used by violence fallback logic.",
    )
    parser.add_argument(
        "--firearm-model",
        default="",
        help="Optional dedicated firearm detector model path (recommended for gun/pistol accuracy).",
    )
    parser.add_argument(
        "--violence-model",
        default="",
        help="Optional violence classifier model path (recommended). If empty, heuristic fallback is used.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam index (default: 0)",
    )
    parser.add_argument(
        "--weapon-conf",
        "--conf",
        dest="weapon_conf",
        type=float,
        default=0.35,
        help="Weapon confidence threshold (default: 0.35)",
    )
    parser.add_argument(
        "--person-conf",
        type=float,
        default=0.30,
        help="Person confidence threshold (default: 0.30)",
    )
    parser.add_argument(
        "--firearm-conf",
        type=float,
        default=0.25,
        help="Firearm confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--violence-conf",
        type=float,
        default=0.40,
        help="Violence confidence threshold for custom classifier (default: 0.40)",
    )
    parser.add_argument(
        "--violence-mode",
        choices=["action", "heuristic"],
        default="action",
        help="Violence backend when no custom model is provided (default: action).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    monitor = SafetyMonitor(
        weapon_model_path=args.weapon_model,
        person_model_path=args.person_model,
        weapon_conf=args.weapon_conf,
        person_conf=args.person_conf,
        firearm_model_path=args.firearm_model or None,
        firearm_conf=args.firearm_conf,
        violence_model_path=args.violence_model or None,
        violence_conf=args.violence_conf,
        violence_mode=args.violence_mode,
    )

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {args.camera_index}. Check your camera and index."
        )

    print("Starting monitoring. Press 'q' to quit.")
    if not args.firearm_model:
        print("Firearm model not provided: gun/pistol recall will likely be low with generic models.")
    if not args.violence_model:
        print(f"Violence model not provided: using '{args.violence_mode}' fallback.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        analysis = monitor.analyze_frame(frame)
        annotated = draw_detections(frame, analysis)
        cv2.imshow("Real-Time Safety Monitor", annotated)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
