"""
pavement.py
-----------
Pavement design engine using traffic data collected by the VNPR system.

Computes:
  - Average Daily Traffic (ADT) per vehicle class
  - Equivalent Single Axle Loads (ESAL)
  - Average Daily ESAs (ADE)
  - Cumulative ESA over design period
  - Recommended pavement layer thickness

Reference: Project Chapter 4, Section 4.4
"""

import math
import pandas as pd
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load Equivalency Factors (LEF) per vehicle class ─────────────────────────
# Standard AASHTO equivalency factors (converts vehicle passes to equivalent
# 80 kN single axle loads)
LOAD_EQUIVALENCY_FACTORS = {
    "motorcycle":    0.0001,
    "car":           0.0008,
    "bus":           0.30,
    "mini_bus":      0.10,
    "light_truck":   0.20,
    "medium_truck":  1.00,
    "heavy_truck":   3.50,
    "articulated":   5.00,
    "unknown":       0.10,
}

DESIGN_PERIOD_YEARS = 20
GROWTH_RATE         = 0.04   # 4% annual traffic growth


def compute_adt(vehicle_counts: dict, count_duration_hours: float = 12) -> dict:
    """
    Compute Average Daily Traffic (ADT) per vehicle class.

    Parameters:
        vehicle_counts        : dict of {vehicle_class: count}
        count_duration_hours  : number of hours the count was collected
    """
    factor = 24.0 / count_duration_hours
    adt = {cls: int(count * factor) for cls, count in vehicle_counts.items()}
    total = sum(adt.values())
    print(f"\n[Pavement] ADT Calculation")
    print(f"  Count duration : {count_duration_hours} hours")
    print(f"  Total ADT      : {total:,} vehicles/day")
    for cls, val in sorted(adt.items(), key=lambda x: x[1], reverse=True):
        print(f"    {cls:<20} {val:>6,}")
    return adt


def compute_daily_esal(adt: dict) -> float:
    """
    Compute Daily ESAL from ADT using load equivalency factors.
    Reference: Project Chapter 4, Section 4.4.1
    """
    daily_esal = sum(
        adt.get(cls, 0) * lef
        for cls, lef in LOAD_EQUIVALENCY_FACTORS.items()
    )
    print(f"\n[Pavement] Daily ESAL : {daily_esal:,.2f}")
    return daily_esal


def compute_cumulative_esal(daily_esal: float,
                             design_period: int = DESIGN_PERIOD_YEARS,
                             growth_rate: float = GROWTH_RATE) -> float:
    """
    Compute Cumulative ESAL over the design period using compound growth.
    Reference: Project Chapter 4, Section 4.4.1
    """
    annual_esal = daily_esal * 365
    cumulative  = annual_esal * ((1 + growth_rate) ** design_period - 1) / growth_rate
    print(f"[Pavement] Cumulative ESAL ({design_period} yrs, {growth_rate*100:.0f}% growth): "
          f"{cumulative:,.0f}")
    return cumulative


def design_pavement_layers(cumulative_esal: float) -> dict:
    """
    Recommend pavement layer thicknesses based on cumulative ESAL.
    Uses simplified AASHTO design guidelines.
    Reference: Project Chapter 4, Section 4.4.2
    """
    # Structural Number (SN) — simplified
    SN = 0.45 * math.log10(max(cumulative_esal, 1)) - 0.20
    SN = max(SN, 2.0)

    # Layer coefficients (AASHTO)
    a1, a2, a3 = 0.44, 0.14, 0.11   # surface, base, subbase

    # Target thicknesses (mm)
    surface  = round(SN / (a1 + a2 + a3) * 25.4 * a1, 0)   # asphalt concrete
    base     = round(SN / (a1 + a2 + a3) * 25.4 * a2, 0)   # crushed stone
    subbase  = round(SN / (a1 + a2 + a3) * 25.4 * a3, 0)   # granular material

    design = {
        "structural_number": round(SN, 2),
        "surface_course_mm":  surface,
        "base_course_mm":     base,
        "subbase_course_mm":  subbase,
        "total_thickness_mm": surface + base + subbase,
    }

    print(f"\n[Pavement] Layer Design")
    print(f"  Structural Number    : {SN:.2f}")
    print(f"  Surface Course       : {surface:.0f} mm  (Asphalt Concrete)")
    print(f"  Base Course          : {base:.0f} mm  (Crushed Stone)")
    print(f"  Subbase Course       : {subbase:.0f} mm  (Granular Material)")
    print(f"  Total Thickness      : {surface + base + subbase:.0f} mm")
    return design


def run_full_analysis(vehicle_counts: dict,
                      count_duration_hours: float = 12,
                      output_csv: str = None) -> dict:
    """
    Complete pavement design pipeline from vehicle counts.

    Returns dict with ADT, daily ESAL, cumulative ESAL, and layer design.
    """
    print("=" * 55)
    print("  VNPR-Pavement: Pavement Design Analysis")
    print("=" * 55)

    adt             = compute_adt(vehicle_counts, count_duration_hours)
    daily_esal      = compute_daily_esal(adt)
    cumulative_esal = compute_cumulative_esal(daily_esal)
    layer_design    = design_pavement_layers(cumulative_esal)

    results = {
        "adt": adt,
        "daily_esal": daily_esal,
        "cumulative_esal": cumulative_esal,
        **layer_design,
    }

    if output_csv:
        pd.DataFrame([results]).to_csv(output_csv, index=False)
        print(f"\n[✓] Results saved to {output_csv}")

    return results


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, json
    from database import get_vehicle_counts

    parser = argparse.ArgumentParser()
    parser.add_argument("--traffic_data", default=None,
                        help="CSV with vehicle_class,count columns (or use DB)")
    parser.add_argument("--hours", type=float, default=12,
                        help="Survey duration in hours")
    args = parser.parse_args()

    if args.traffic_data:
        df     = pd.read_csv(args.traffic_data)
        counts = dict(zip(df["vehicle_class"], df["count"]))
    else:
        counts = get_vehicle_counts()
        if not counts:
            # Demo counts from Nsukka-Enugu Road survey
            counts = {
                "car": 1240, "bus": 185, "mini_bus": 310,
                "light_truck": 95, "heavy_truck": 42,
                "motorcycle": 520, "articulated": 18,
            }
            print("[INFO] Using demo traffic counts.")

    run_full_analysis(counts, count_duration_hours=args.hours,
                      output_csv=os.path.join(RESULTS_DIR, "pavement_design.csv"))
