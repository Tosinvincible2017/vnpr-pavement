"""
detection.py
------------
YOLOv8-based vehicle and license plate detection pipeline.

Handles:
  - Single image detection
  - Video frame-by-frame detection
  - Real-time webcam/camera feed
  - Bounding box extraction for downstream OCR

Reference: Project Chapter 3, Section 3.3.3
"""

import cv2
import os
import torch
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH  = os.path.join("models", "best.pt")
CONF_THRESH = 0.5
IOU_THRESH  = 0.45
IMG_SIZE    = 640


def load_model(model_path: str = MODEL_PATH) -> YOLO:
    """Load a trained YOLOv8 model."""
    if not os.path.exists(model_path):
        print(f"[INFO] Model not found at {model_path}. Loading pretrained YOLOv8n...")
        return YOLO("yolov8n.pt")
    print(f"[INFO] Loading model from {model_path}")
    return YOLO(model_path)


def detect_image(model: YOLO, image_path: str, save_dir: str = "results") -> list:
    """
    Run detection on a single image.

    Returns:
        List of dicts with keys: bbox (x1,y1,x2,y2), conf, class_id, class_name
    """
    results = model.predict(
        source=image_path,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        imgsz=IMG_SIZE,
        save=True,
        project=save_dir,
    )
    detections = []
    for r in results:
        for box in r.boxes:
            detections.append({
                "bbox":       box.xyxy[0].tolist(),
                "conf":       float(box.conf),
                "class_id":   int(box.cls),
                "class_name": model.names[int(box.cls)],
            })
    return detections


def detect_video(model: YOLO, video_path: str,
                 save_dir: str = "results", show: bool = False) -> list:
    """
    Run detection on each frame of a video.
    Reference: Project Chapter 3, Section 3.3.1–3.3.2

    Returns:
        List of per-frame detection lists
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    os.makedirs(save_dir, exist_ok=True)
    frame_results = []
    frame_idx     = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess: resize and normalize
        frame_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

        results     = model.predict(source=frame_resized, conf=CONF_THRESH,
                                    iou=IOU_THRESH, verbose=False)
        detections  = []

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf       = float(box.conf)
                class_name = model.names[int(box.cls)]

                detections.append({
                    "frame":      frame_idx,
                    "bbox":       [x1, y1, x2, y2],
                    "conf":       conf,
                    "class_name": class_name,
                })

                # Draw bounding box
                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_resized, f"{class_name} {conf:.2f}",
                            (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 2)

        if show:
            cv2.imshow("VNPR Detection", frame_resized)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_results.append(detections)
        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Processed {frame_idx} frames. Detections: {sum(len(d) for d in frame_results)}")
    return frame_results


def crop_plate_regions(image: "np.ndarray", detections: list,
                       class_filter: str = "license_plate") -> list:
    """
    Crop detected license plate regions from an image for OCR.
    Reference: Project Chapter 3, Section 3.3.3
    """
    crops = []
    for det in detections:
        if class_filter.lower() not in det["class_name"].lower():
            continue
        x1, y1, x2, y2 = map(int, det["bbox"])
        crop = image[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append({"crop": crop, "conf": det["conf"], "bbox": det["bbox"]})
    return crops


if __name__ == "__main__":
    import sys
    source = sys.argv[1] if len(sys.argv) > 1 else "data/raw/test_images"
    model  = load_model()

    if source.endswith((".mp4", ".avi", ".mov")):
        frame_results = detect_video(model, source, show=True)
    else:
        for img_path in Path(source).glob("*.jpg"):
            dets = detect_image(model, str(img_path))
            print(f"{img_path.name}: {len(dets)} detections")
