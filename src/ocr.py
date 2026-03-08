"""
ocr.py
------
EasyOCR-based license plate text extraction.
Reference: Project Chapter 3, Section 3.3.4
"""

import re
import cv2
import numpy as np

try:
    import easyocr
    _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("[WARN] EasyOCR not installed. Run: pip install easyocr")


def preprocess_plate(crop: np.ndarray) -> np.ndarray:
    """
    Enhance plate crop for OCR:
    - Resize to minimum height
    - Convert to grayscale
    - Apply adaptive thresholding
    Reference: Project Chapter 3, Section 3.3.2
    """
    if crop is None or crop.size == 0:
        return crop

    # Resize to minimum height of 60px
    h, w = crop.shape[:2]
    if h < 60:
        scale = 60 / h
        crop  = cv2.resize(crop, (int(w * scale), 60))

    gray     = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    enhanced = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    return enhanced


def extract_plate_text(crop: np.ndarray) -> str:
    """
    Extract alphanumeric text from a license plate crop using EasyOCR.

    Returns:
        Cleaned plate string (e.g. 'ABC-123-XY') or empty string on failure.
    """
    if not OCR_AVAILABLE or crop is None or crop.size == 0:
        return ""

    processed = preprocess_plate(crop)
    results   = _reader.readtext(processed, detail=0, paragraph=False)
    raw_text  = " ".join(results).upper().strip()

    # Clean: keep only alphanumeric characters and hyphens
    cleaned = re.sub(r"[^A-Z0-9\-]", "", raw_text)
    return cleaned


def match_ground_truth(plate_text: str, ground_truth: dict) -> dict:
    """
    Compare extracted plate text against ground truth file.
    Returns character-level accuracy metrics.
    Reference: Project Chapter 3, Section 3.3.5
    """
    if plate_text not in ground_truth:
        return {"matched": False, "char_accuracy": 0.0}

    gt    = ground_truth[plate_text]
    n_correct = sum(a == b for a, b in zip(plate_text, gt))
    char_acc  = n_correct / max(len(gt), 1)
    return {"matched": True, "char_accuracy": round(char_acc, 4), "ground_truth": gt}
