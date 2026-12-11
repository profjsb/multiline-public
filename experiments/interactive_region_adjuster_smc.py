#!/usr/bin/env python
"""Interactive tool to adjust LMC regions for SMC data.

Displays LMC regions offset by 0.7 mag on SMC data.
Allows vertical dragging to adjust offset for each region.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

# =============================================================================
# Load LMC regions
# =============================================================================
print("Loading LMC regions...")
_parser = argparse.ArgumentParser(description="Shift LMC regions vertically onto the SMC")
_parser.add_argument("--lmc-regions", default="experiments/em_initial_regions_lmc.json")
_parser.add_argument(
    "--output",
    default="experiments/regions/smc_adjusted.json",
    help="Output JSON (the committed experiments/em_initial_regions_smc.json is never overwritten by default)",
)
ARGS = _parser.parse_args()

with open(ARGS.lmc_regions) as f:
    lmc_data = json.load(f)

lmc_regions = lmc_data["regions"]
print(f"Loaded {len(lmc_regions)} LMC regions")

# =============================================================================
# Load SMC data
# =============================================================================
print("\nLoading SMC LPV dataset...")
smc_data = pd.read_parquet("data/ogle_cepheids/ogle_smc_lpvs.parquet")

# Filter for valid period and Wesenheit measurements
smc_valid = smc_data[
    (smc_data["Per1"].notna()) & (smc_data["W_JK"].notna()) & (smc_data["e_W_JK"].notna())
].copy()

# Use all SMC data
smc_valid["log_period"] = np.log10(smc_valid["Per1"])

print(f"SMC: n={len(smc_valid):,} LPVs")
print(
    f"  Log period range: {smc_valid['log_period'].min():.2f} - {smc_valid['log_period'].max():.2f}"
)
print(f"  W_JK range: {smc_valid['W_JK'].min():.2f} - {smc_valid['W_JK'].max():.2f}")

# =============================================================================
# Interactive region adjuster
# =============================================================================


class RegionAdjuster:
    def __init__(self, ax, lmc_regions, initial_offset=0.7):
        self.ax = ax
        self.lmc_regions = lmc_regions
        self.initial_offset = initial_offset

        # Create SMC regions by offsetting LMC regions
        self.smc_regions = []
        self.region_offsets = []  # Track individual offsets for each region
        self.polygon_objects = []
        self.text_objects = []

        self.region_colors = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ]

        # For dragging
        self.dragging = False
        self.drag_region_idx = None
        self.drag_start_y = None

        # Initialize regions with default offset
        for i, lmc_region in enumerate(lmc_regions):
            self.region_offsets.append(initial_offset)
            self.add_region(i, initial_offset)

        # Connect event handlers
        self.cid_press = ax.figure.canvas.mpl_connect("button_press_event", self.on_press)
        self.cid_release = ax.figure.canvas.mpl_connect("button_release_event", self.on_release)
        self.cid_motion = ax.figure.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.cid_key = ax.figure.canvas.mpl_connect("key_press_event", self.on_key)

        print("\n" + "=" * 70)
        print("INTERACTIVE REGION ADJUSTMENT FOR SMC")
        print("=" * 70)
        print("Instructions:")
        print("  - LMC regions are shown with initial 0.7 mag offset")
        print("  - Click and drag any region UP or DOWN to adjust offset")
        print("  - Horizontal position is fixed (same as LMC)")
        print("  - Press 's' to save adjusted regions to SMC JSON file")
        print("  - Press 'r' to reset all regions to 0.7 mag offset")
        print("  - Press 'q' to quit without saving")
        print("  - Close window when done")
        print("=" * 70 + "\n")

    def add_region(self, region_idx, y_offset):
        """Add or update a region with the given y_offset."""
        lmc_region = self.lmc_regions[region_idx]

        # Offset the y-coordinates
        points_offset = []
        for x, y in lmc_region["points"]:
            points_offset.append([x, y + y_offset])

        # Store SMC region info
        smc_region = {
            "region_number": region_idx + 1,
            "points": points_offset,
            "x_min": lmc_region["x_min"],
            "x_max": lmc_region["x_max"],
            "y_min": lmc_region["y_min"] + y_offset,
            "y_max": lmc_region["y_max"] + y_offset,
            "slope_estimate": lmc_region["slope_estimate"],
            "intercept_estimate": lmc_region["intercept_estimate"] + y_offset,
            "offset_from_lmc": y_offset,
        }

        if region_idx < len(self.smc_regions):
            self.smc_regions[region_idx] = smc_region
        else:
            self.smc_regions.append(smc_region)

    def draw_regions(self):
        """Draw all regions."""
        # Clear existing polygons and text
        for poly in self.polygon_objects:
            poly.remove()
        for txt in self.text_objects:
            txt.remove()

        self.polygon_objects = []
        self.text_objects = []

        # Draw all regions
        for i, smc_region in enumerate(self.smc_regions):
            color_idx = i % len(self.region_colors)
            color = self.region_colors[color_idx]

            points_array = np.array(smc_region["points"])
            polygon = Polygon(
                points_array,
                alpha=0.3,
                facecolor=color,
                edgecolor=color,
                linewidth=2,
                zorder=1,
                picker=True,
            )  # Make pickable for dragging
            polygon.region_idx = i  # Store region index
            self.ax.add_patch(polygon)
            self.polygon_objects.append(polygon)

            # Add region label
            center_x = np.mean(points_array[:, 0])
            center_y = np.mean(points_array[:, 1])

            offset_val = self.region_offsets[i]
            label_text = f"{i + 1}\n({offset_val:+.2f})"

            txt = self.ax.text(
                center_x,
                center_y,
                label_text,
                fontsize=11,
                fontweight="bold",
                color=color,
                ha="center",
                va="center",
                zorder=15,
                bbox=dict(boxstyle="round", facecolor="white", edgecolor=color, alpha=0.9),
            )
            self.text_objects.append(txt)

        self.ax.figure.canvas.draw()

    def on_press(self, event):
        """Handle mouse press - check if clicking on a region."""
        if event.inaxes != self.ax:
            return

        # Check if clicked on any polygon
        for i, poly in enumerate(self.polygon_objects):
            contains, _ = poly.contains(event)
            if contains:
                self.dragging = True
                self.drag_region_idx = i
                self.drag_start_y = event.ydata
                print(f"  Grabbed region {i + 1} (current offset: {self.region_offsets[i]:+.2f})")
                break

    def on_release(self, event):
        """Handle mouse release - stop dragging."""
        if self.dragging:
            print(
                f"  Released region {self.drag_region_idx + 1} (new offset: {self.region_offsets[self.drag_region_idx]:+.2f})"
            )
        self.dragging = False
        self.drag_region_idx = None
        self.drag_start_y = None

    def on_motion(self, event):
        """Handle mouse motion - drag region vertically."""
        if not self.dragging or event.inaxes != self.ax:
            return

        # Calculate y displacement
        dy = event.ydata - self.drag_start_y

        # Update offset for this region
        new_offset = self.region_offsets[self.drag_region_idx] + dy
        self.region_offsets[self.drag_region_idx] = new_offset

        # Update region with new offset
        self.add_region(self.drag_region_idx, new_offset)

        # Redraw
        self.draw_regions()

        # Update drag start for smooth dragging
        self.drag_start_y = event.ydata

    def on_key(self, event):
        """Handle keyboard events."""
        if event.key == "s":
            # Save and quit
            self.save_regions()
            plt.close(self.ax.figure)

        elif event.key == "r":
            # Reset all regions to initial offset
            print(f"\n  Resetting all regions to {self.initial_offset:+.2f} mag offset...")
            for i in range(len(self.region_offsets)):
                self.region_offsets[i] = self.initial_offset
                self.add_region(i, self.initial_offset)
            self.draw_regions()
            print("  Done!")

        elif event.key == "q":
            # Quit without saving
            print("\nQuitting without saving.")
            plt.close(self.ax.figure)

    def save_regions(self):
        """Save SMC regions to JSON file."""
        output_file = Path(ARGS.output)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        output = {
            "galaxy": "SMC",
            "n_regions": len(self.smc_regions),
            "note": "Regions adapted from LMC with vertical offsets",
            "regions": self.smc_regions,
        }

        with open(output_file, "w") as f:
            json.dump(output, f, indent=2)

        print("\n" + "=" * 70)
        print(f"SAVED {len(self.smc_regions)} REGIONS to {output_file}")
        print("=" * 70)

        for i, region in enumerate(self.smc_regions):
            print(f"\nRegion {i + 1}:")
            print(f"  Domain: log(P) ∈ [{region['x_min']:.3f}, {region['x_max']:.3f}]")
            print(f"  Range:  W_JK ∈ [{region['y_min']:.3f}, {region['y_max']:.3f}]")
            print(f"  Offset from LMC: {region['offset_from_lmc']:+.3f} mag")
            print(f"  Slope estimate: {region['slope_estimate']:.3f}")

        print("\nYou can now use these regions for smart SMC EM initialization.")
        print("=" * 70 + "\n")


# =============================================================================
# Create SMC plot
# =============================================================================
fig, ax = plt.subplots(1, 1, figsize=(10, 10))

# Plot SMC data as scatter points
ax.scatter(
    smc_valid["log_period"],
    smc_valid["W_JK"],
    s=0.5,
    c="black",
    alpha=0.3,
    rasterized=True,
    zorder=0,
)

# Set axis ranges
ax.set_xlim(0.8, 3.4)
ax.set_ylim(13.5, 7.5)  # Inverted for magnitudes

ax.set_xlabel("log($P_1$/days)", fontsize=14)
ax.set_ylabel("$W_{JK}$", fontsize=14)
ax.set_title(
    "SMC Long Period Variables - Adjust LMC Regions (Drag Up/Down)", fontsize=14, fontweight="bold"
)
ax.grid(True, alpha=0.3)

# Initialize region adjuster
region_adjuster = RegionAdjuster(ax, lmc_regions, initial_offset=0.7)
region_adjuster.draw_regions()

plt.tight_layout()
plt.show()

# After closing, print summary
if region_adjuster.smc_regions:
    print(f"\nFinal count: {len(region_adjuster.smc_regions)} SMC regions defined")
    print("\nFinal offsets from LMC:")
    for i, offset in enumerate(region_adjuster.region_offsets):
        print(f"  Region {i + 1}: {offset:+.3f} mag")
else:
    print("\nNo regions were defined")
