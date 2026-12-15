"""Real-time pothole detection CLI for dashcam videos or live webcams."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def draw_hud(frame, fps: float, infer_ms: float, pothole_count: int):
    """Draw a translucent telemetry HUD overlay on the top-left of the frame."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (350, 98), (15, 15, 20), -1)
    annotated = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)

    cv2.putText(
        annotated,
        f"FPS: {fps:.1f} ({infer_ms:.1f} ms)",
        (22, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 170),
        2,
    )
    cv2.putText(
        annotated,
        f"Potholes in frame: {pothole_count}",
        (22, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    if pothole_count > 0:
        cv2.putText(
            annotated,
            "! ROAD HAZARD AHEAD !",
            (22, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 100, 255),
            2,
        )
    return annotated


def parse_source(source: str) -> int | str:
    """Interpret numeric strings (e.g. '0') as webcam device indices."""
    return int(source) if source.isdigit() else source


def run_inference(
    weights: Path,
    source: str,
    output: Path | None,
    conf: float,
    imgsz: int,
    device: str | None,
    show: bool,
) -> None:
    """Run real-time pothole detection over a video file or camera stream."""
    if not weights.exists():
        raise FileNotFoundError(
            f"Weights not found at {weights}. Export best.pt or best.onnx from Kaggle first."
        )

    model = YOLO(str(weights), task="detect")
    cap = cv2.VideoCapture(parse_source(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
        )

    frame_count = 0
    total_detections = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            predict_kwargs = {"imgsz": imgsz, "conf": conf, "verbose": False}
            if device is not None:
                predict_kwargs["device"] = device
            results = model.predict(frame, **predict_kwargs)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(infer_ms, 1e-3)

            boxes = results[0].boxes
            n_potholes = len(boxes) if boxes is not None else 0
            total_detections += n_potholes

            annotated = draw_hud(results[0].plot(line_width=2), fps, infer_ms, n_potholes)

            if writer is not None:
                writer.write(annotated)

            if show:
                cv2.imshow("Real-Time Pothole Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames (total detections: {total_detections}).")
    if output is not None:
        print(f"Saved annotated video to: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time pothole detection with YOLO11/ONNX.")
    parser.add_argument("--weights", type=Path, default=Path("weights/best.pt"), help="Path to .pt or .onnx weights.")
    parser.add_argument("--source", type=str, default="0", help="Video path or webcam index (default: 0).")
    parser.add_argument("--output", type=Path, default=None, help="Optional output .mp4 path.")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold (default: 0.45).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. '0' or 'cpu').")
    parser.add_argument("--show", action="store_true", help="Display real-time OpenCV window.")
    args = parser.parse_args()

    run_inference(
        weights=args.weights,
        source=args.source,
        output=args.output,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        show=args.show,
    )


if __name__ == "__main__":
    main()
