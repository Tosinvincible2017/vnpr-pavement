"""
pavement_design.py
------------------
Pavement thickness design using traffic data collected by the VNPR system.

Computes:
  - Average Daily Traffic (ADT) from VNPR vehicle counts
  - Equivalent Single Axle Load (ESAL) per vehicle class
  - Design-life cumulative ESAL
  - Required pavement layer thicknesses (AASHTO method)

Reference: Project Chapter 2, Section 2.8 | Chapter 4, Section 4.4
Location:  Nsukka–Enugu Road, Nigeria
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Load Equivalency Factors (LEF) by vehicle class ───────────────────────────
# Source: AASHTO Guide for Pavement Design, TRL Overseas Road Note 40

LOAD_EQUIVALENCY_FACTORS = {
    "car":           0.0004,   # Passenger car
    "motorcycle":    0.0001,   # Motorcycle / okada
    "minibus":       0.30,     # Minibus / danfo
    "bus":           1.00,     # Standard bus
    "light_truck":   0.50,     # Light goods vehicle
    "medium_truck":  2.10,     # Medium truck (2-axle)
    "heavy_truck":   4.50,     # Heavy truck (3+ axle)
    "articulated":   8.20,     # Articulated / trailer
}

GROWTH_RATE    = 0.05   # 5% annual traffic growth rate
DESIGN_LIFE    = 20     # years


# ── ADT Calculation ────────────────────────────────────────────────────────────

def compute_adt(vehicle_counts: dict, monitoring_days: int = 1) -> dict:
    """
    Compute Average Daily Traffic (ADT) from VNPR vehicle counts.

    Args:
        vehicle_counts: dict of {vehicle_class: total_count_over_monitoring_period}
        monitoring_days: number of days the VNPR system monitored

    Returns:
        dict of {vehicle_class: adt_per_day}
    """
    adt = {cls: count / monitoring_days for cls, count in vehicle_counts.items()}
    total_adt = sum(adt.values())
    print(f"[ADT] Total ADT: {total_adt:.0f} vehicles/day")
    for cls, val in adt.items():
        print(f"  {cls:<20}: {val:.1f} vehicles/day")
    return adt


# ── ESAL Calculation ───────────────────────────────────────────────────────────

def compute_daily_esal(adt: dict) -> float:
    """
    Compute daily ESAL from ADT and load equivalency factors.
    Reference: Project Section 2.8.3 | Chapter 4, Section 4.4.1
    """
    daily_esal = sum(
        adt.get(cls, 0) * lef
        for cls, lef in LOAD_EQUIVALENCY_FACTORS.items()
    )
    print(f"[ESAL] Daily ESAL: {daily_esal:.2f}")
    return daily_esal


def compute_cumulative_esal(daily_esal: float,
                             growth_rate: float = GROWTH_RATE,
                             design_life: int = DESIGN_LIFE) -> float:
    """
    Compute cumulative design-life ESAL using compound growth formula.

    ESAL_cumulative = daily_esal × 365 × [(1+r)^n - 1] / r
    """
    growth_factor  = ((1 + growth_rate) ** design_life - 1) / growth_rate
    cumulative     = daily_esal * 365 * growth_factor
    print(f"[ESAL] Cumulative ESAL ({design_life} yrs, {growth_rate*100:.0f}% growth): "
          f"{cumulative:,.0f}")
    return cumulative


# ── Pavement Layer Design ──────────────────────────────────────────────────────

def design_pavement_layers(cumulative_esal: float) -> dict:
    """
    Determine pavement layer thicknesses based on cumulative ESAL.
    Based on AASHTO 1993 Pavement Design Guide and TRL Road Note 40.

    Reference: Project Chapter 4, Section 4.4.2
    """
    print(f"\n[Pavement Design] Cumulative ESAL: {cumulative_esal:,.0f}")

    if cumulative_esal < 5e5:
        category = "Light"
        wearing_course_mm  = 40
        binder_course_mm   = 0
        base_course_mm     = 150
        subbase_mm         = 200
    elif cumulative_esal < 3e6:
        category = "Medium"
        wearing_course_mm  = 50
        binder_course_mm   = 60
        base_course_mm     = 200
        subbase_mm         = 250
    elif cumulative_esal < 1e7:
        category = "Heavy"
        wearing_course_mm  = 60
        binder_course_mm   = 80
        base_course_mm     = 250
        subbase_mm         = 300
    else:
        category = "Very Heavy"
        wearing_course_mm  = 75
        binder_course_mm   = 100
        base_course_mm     = 300
        subbase_mm         = 350

    layers = {
        "traffic_category":  category,
        "wearing_course_mm": wearing_course_mm,
        "binder_course_mm":  binder_course_mm,
        "base_course_mm":    base_course_mm,
        "subbase_mm":        subbase_mm,
        "total_thickness_mm": wearing_course_mm + binder_course_mm + base_course_mm + subbase_mm,
    }

    print(f"  Traffic Category  : {category}")
    print(f"  Wearing Course    : {wearing_course_mm} mm")
    print(f"  Binder Course     : {binder_course_mm} mm")
    print(f"  Base Course       : {base_course_mm} mm")
    print(f"  Sub-Base          : {subbase_mm} mm")
    print(f"  Total Thickness   : {layers['total_thickness_mm']} mm")
    return layers


# ── Visualisation ──────────────────────────────────────────────────────────────

def plot_vehicle_distribution(adt: dict, save_path: str = None):
    """Bar chart of ADT by vehicle class."""
    fig, ax = plt.subplots(figsize=(10, 5))
    classes = list(adt.keys())
    values  = list(adt.values())
    colors  = plt.cm.tab10(np.linspace(0, 1, len(classes)))
    ax.bar(classes, values, color=colors, edgecolor="white")
    ax.set_title("Average Daily Traffic (ADT) by Vehicle Class\nNsukka–Enugu Road",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Vehicle Class")
    ax.set_ylabel("ADT (vehicles/day)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, "adt_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[✓] Saved: {path}")


def plot_pavement_layers(layers: dict, save_path: str = None):
    """Stacked bar diagram of pavement layer thicknesses."""
    layer_names = ["Wearing Course", "Binder Course", "Base Course", "Sub-Base"]
    thicknesses = [
        layers["wearing_course_mm"],
        layers["binder_course_mm"],
        layers["base_course_mm"],
        layers["subbase_mm"],
    ]
    colors = ["#F44336", "#FF9800", "#4CAF50", "#2196F3"]

    fig, ax = plt.subplots(figsize=(5, 8))
    bottom = 0
    for name, thick, color in zip(layer_names, thicknesses, colors):
        if thick > 0:
            ax.bar(0, thick, bottom=bottom, color=color,
                   edgecolor="white", width=0.5, label=f"{name} ({thick} mm)")
            ax.text(0, bottom + thick / 2, f"{name}\n{thick} mm",
                    ha="center", va="center", fontsize=9, color="white", fontweight="bold")
            bottom += thick

    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(0, bottom * 1.1)
    ax.set_xticks([])
    ax.set_ylabel("Depth (mm)")
    ax.set_title(f"Pavement Layer Design\n({layers['traffic_category']} Traffic)\n"
                 f"Total: {layers['total_thickness_mm']} mm",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, "pavement_layers.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[✓] Saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  VNPR Pavement Design — Nsukka–Enugu Road")
    print("=" * 55)

    # Example vehicle counts from VNPR system (1 day monitoring)
    vehicle_counts = {
        "car":           1842,
        "motorcycle":    623,
        "minibus":       310,
        "bus":           148,
        "light_truck":   95,
        "medium_truck":  67,
        "heavy_truck":   34,
        "articulated":   12,
    }

    adt            = compute_adt(vehicle_counts, monitoring_days=1)
    daily_esal     = compute_daily_esal(adt)
    cum_esal       = compute_cumulative_esal(daily_esal)
    layers         = design_pavement_layers(cum_esal)

    plot_vehicle_distribution(adt)
    plot_pavement_layers(layers)

    print("\n[✓] Pavement design complete.")


if __name__ == "__main__":
    main()
