"""
database.py
-----------
Supabase (PostgreSQL) integration for storing and querying
vehicle and license plate detection records.

Reference: Project Chapter 3, Section 3.4
"""

import os
from datetime import datetime

try:
    from supabase import create_client, Client
    SUPABASE_AVAILABLE = True
except ImportError:
    SUPABASE_AVAILABLE = False
    print("[WARN] supabase-py not installed. Run: pip install supabase")

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")

TABLE_NAME = "vehicle_detections"

_client = None


def get_client():
    """Lazy-initialise Supabase client."""
    global _client
    if _client is None and SUPABASE_AVAILABLE and SUPABASE_URL and SUPABASE_KEY:
        _client = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _client


def save_detection(detection: dict) -> bool:
    """
    Insert a detection record into the Supabase database.

    Expected detection fields:
        plate_text, confidence, class, timestamp, bbox (tuple)
    """
    client = get_client()
    if client is None:
        print(f"[DB] (offline) Would save: {detection.get('plate_text', '')}")
        return False

    x1, y1, x2, y2 = detection.get("bbox", (0, 0, 0, 0))
    record = {
        "plate_text":  detection.get("plate_text", ""),
        "vehicle_class": detection.get("class", "unknown"),
        "confidence":  detection.get("confidence", 0.0),
        "timestamp":   detection.get("timestamp", datetime.now().isoformat()),
        "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
    }
    try:
        client.table(TABLE_NAME).insert(record).execute()
        return True
    except Exception as e:
        print(f"[DB ERROR] {e}")
        return False


def query_all() -> list:
    """Retrieve all stored detection records."""
    client = get_client()
    if client is None:
        return []
    try:
        response = client.table(TABLE_NAME).select("*").order("timestamp").execute()
        return response.data
    except Exception as e:
        print(f"[DB ERROR] {e}")
        return []


def query_by_plate(plate_text: str) -> list:
    """Look up all detections for a specific plate number."""
    client = get_client()
    if client is None:
        return []
    try:
        response = (client.table(TABLE_NAME)
                    .select("*")
                    .eq("plate_text", plate_text)
                    .execute())
        return response.data
    except Exception as e:
        print(f"[DB ERROR] {e}")
        return []


def get_vehicle_counts() -> dict:
    """Aggregate vehicle counts by class for traffic analysis."""
    records = query_all()
    counts  = {}
    for r in records:
        cls = r.get("vehicle_class", "unknown")
        counts[cls] = counts.get(cls, 0) + 1
    return counts
