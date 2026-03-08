"""
detect.py
---------
YOLOv8-based vehicle and license plate detection pipeline.

Usage:
    python src/detect.py --source path/to/video.mp4
    python src/detect.py --source path/to/image.jpg
    python src/detect.py --source 0          # webcam

Reference: Project Chapter 3, Sections 3.2.7 and 3.3
"""

import os
import cv2
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from ocr import extract_plate_text
from database import save_detection

MODEL_PATH   = os.path.join("models", "yolov8_plate.pt")
CONF_THRESH  = 0.45
IOU_THRESH   = 0.50
OUTPUT_DIR   = os.path.join("results", "detections")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_model(model_path: str = MODEL_PATH) -> YOLO:
    """Load fine-tuned YOLOv8 model."""
    if not os.path.exists(model_path):
        print(f"[INFO] Custom weights not found. Loading YOLOv8n pretrained...")
        return YOLO("yolov8n.pt")
    print(f"[INFO] Loading model: {model_path}")
    return YOLO(model_path)


def process_frame(frame: np.ndarray, model: YOLO) -> tuple:
    """
    Run YOLOv8 detection on a single frame.

    Returns:
        annotated_frame : Frame with bounding boxes drawn
        detections      : List of dicts with bbox, confidence, class, plate_text
    """
    results    = model(frame, conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)
    detections = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf  = float(box.conf[0])
            cls   = int(box.cls[0])
            label = model.names[cls]

            # Crop plate region and run OCR
            plate_text = ""
            if label.lower() in ["license_plate", "plate", "numberplate"]:
                crop       = frame[y1:y2, x1:x2]
                plate_text = extract_plate_text(crop)

            detections.append({
                "bbox":       (x1, y1, x2, y2),
                "confidence": round(conf, 3),
                "class":      label,
                "plate_text": plate_text,
                "timestamp":  datetime.now().isoformat(),
            })

            # Draw bounding box
            color = (0, 255, 0) if plate_text else (255, 140, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            display = f"{label} {conf:.2f}" + (f" | {plate_text}" if plate_text else "")
            cv2.putText(frame, display, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return frame, detections


def run_on_video(source, model: YOLO, save_output: bool = True):
    """Process video file or webcam stream frame by frame."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")

    # Output writer
    writer = None
    if save_output and not isinstance(source, int):
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        out_path = os.path.join(OUTPUT_DIR, Path(str(source)).stem + "_detected.mp4")
        writer   = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        print(f"[INFO] Saving output to: {out_path}")

    all_detections = []
    frame_count    = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        annotated, dets = process_frame(frame, model)
        all_detections.extend(dets)

        # Save detections with plates to database
        for d in dets:
            if d["plate_text"]:
                save_detection(d)

        if writer:
            writer.write(annotated)

        if frame_count % 50 == 0:
            print(f"  Processed {frame_count} frames | Detections: {len(all_detections)}")

    cap.release()
    if writer:
        writer.release()

    print(f"\n[✓] Done. Frames: {frame_count} | Total detections: {len(all_detections)}")
    return all_detections


def run_on_image(image_path: str, model: YOLO):
    """Process a single image."""
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    annotated, detections = process_frame(frame, model)
    out_path = os.path.join(OUTPUT_DIR, Path(image_path).stem + "_detected.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"[✓] Saved: {out_path}")

    for d in detections:
        print(f"  {d['class']:20s} conf={d['confidence']:.3f}  plate='{d['plate_text']}'")
        if d["plate_text"]:
            save_detection(d)

    return detections


def main():
    parser = argparse.ArgumentParser(description="VNPR Detection Pipeline")
    parser.add_argument("--source", default="0",
                        help="Video path, image path, or webcam index (default: 0)")
    parser.add_argument("--model",  default=MODEL_PATH,
                        help="Path to YOLOv8 weights")
    parser.add_argument("--no-save", action="store_true",
                        help="Disable saving output video")
    args = parser.parse_args()

    model = load_model(args.model)

    # Determine source type
    source = int(args.source) if args.source.isdigit() else args.source
    if isinstance(source, str) and Path(source).suffix.lower() in [".jpg", ".jpeg", ".png"]:
        run_on_image(source, model)
    else:
        run_on_video(source, model, save_output=not args.no_save)


if __name__ == "__main__":
    main()
