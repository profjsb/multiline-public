#!/usr/bin/env python
"""Interactive tool to draw regions for EM fitting initialization.

Click 3 points to define a triangular region. The region defines the domain and range
for each mixture component, allowing smart initialization.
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
# Load LMC data
# =============================================================================
print("Loading LMC LPV dataset...")
lmc_data = pd.read_parquet("data/ogle_cepheids/ogle_lmc_lpvs.parquet")

# Filter for valid period and Wesenheit measurements
lmc_valid = lmc_data[
    (lmc_data["Per1"].notna()) & (lmc_data["W_JK"].notna()) & (lmc_data["e_W_JK"].notna())
].copy()

# Use 50% of data for better visualization
lmc_valid = lmc_valid.sample(frac=0.5, random_state=42).copy()
lmc_valid["log_period"] = np.log10(lmc_valid["Per1"])

print(f"LMC: n={len(lmc_valid):,} LPVs")
print(
    f"  Log period range: {lmc_valid['log_period'].min():.2f} - {lmc_valid['log_period'].max():.2f}"
)
print(f"  W_JK range: {lmc_valid['W_JK'].min():.2f} - {lmc_valid['W_JK'].max():.2f}")

# =============================================================================
# Interactive plotting
# =============================================================================


_parser = argparse.ArgumentParser(description="Draw LMC regions interactively")
_parser.add_argument(
    "--output",
    default="experiments/regions/lmc_drawn.json",
    help="Output JSON (the committed experiments/em_initial_regions_lmc.json is never overwritten by default)",
)
ARGS = _parser.parse_args()


class RegionDrawer:
    def __init__(self, ax, x_data, y_data):
        self.ax = ax
        self.x_data = x_data
        self.y_data = y_data
        self.regions = []  # List of completed regions
        self.current_points = []  # Points for current region being drawn
        self.point_objects = []  # Visual markers for current points
        self.polygon_objects = []  # Visual polygons for completed regions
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

        # Connect event handlers
        self.cid_click = ax.figure.canvas.mpl_connect("button_press_event", self.on_click)
        self.cid_key = ax.figure.canvas.mpl_connect("key_press_event", self.on_key)

        print("\n" + "=" * 70)
        print("INTERACTIVE REGION DRAWING")
        print("=" * 70)
        print("Instructions:")
        print("  - Click 4 points to define a quadrilateral region")
        print("  - Region closes automatically after 4th click")
        print("  - Press 'd' to delete last clicked point")
        print("  - Press 'u' to undo last completed region")
        print("  - Press 's' to save regions to file")
        print("  - Press 'q' to quit without saving")
        print("  - Close window when done")
        print("=" * 70 + "\n")

    def on_click(self, event):
        if event.inaxes != self.ax:
            return

        x, y = event.xdata, event.ydata
        self.current_points.append((x, y))

        # Plot the point
        (point,) = self.ax.plot(x, y, "ro", markersize=8, zorder=10)
        self.point_objects.append(point)
        self.ax.figure.canvas.draw()

        print(f"  Point {len(self.current_points)}: log(P)={x:.3f}, W_JK={y:.3f}")

        if len(self.current_points) == 4:
            # Draw completed quadrilateral region
            self.complete_region()

    def complete_region(self):
        """Complete the current region and reset for next one."""
        if len(self.current_points) != 4:
            return

        # Get color for this region
        color_idx = len(self.regions) % len(self.region_colors)
        color = self.region_colors[color_idx]

        # Create polygon
        points_array = np.array(self.current_points)
        polygon = Polygon(
            points_array, alpha=0.3, facecolor=color, edgecolor=color, linewidth=2, zorder=1
        )
        self.ax.add_patch(polygon)
        self.polygon_objects.append(polygon)

        # Calculate region properties
        x_coords = points_array[:, 0]
        y_coords = points_array[:, 1]

        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()

        # Fit a line to the points to get slope estimate
        slope, intercept = np.polyfit(x_coords, y_coords, 1)

        region_info = {
            "region_number": len(self.regions) + 1,
            "points": [(float(x), float(y)) for x, y in self.current_points],
            "x_min": float(x_min),
            "x_max": float(x_max),
            "y_min": float(y_min),
            "y_max": float(y_max),
            "slope_estimate": float(slope),
            "intercept_estimate": float(intercept),
        }

        self.regions.append(region_info)

        # Add region label
        center_x = np.mean(x_coords)
        center_y = np.mean(y_coords)
        self.ax.text(
            center_x,
            center_y,
            f"{len(self.regions)}",
            fontsize=14,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            zorder=15,
            bbox=dict(boxstyle="circle", facecolor="white", edgecolor=color, alpha=0.8),
        )

        print(f"  → Region {len(self.regions)} completed:")
        print(f"      Domain: log(P) ∈ [{x_min:.3f}, {x_max:.3f}]")
        print(f"      Range:  W_JK ∈ [{y_min:.3f}, {y_max:.3f}]")
        print(f"      Slope estimate: {slope:.3f}")
        print()

        # Clear current points for next region
        self.current_points = []
        for point in self.point_objects:
            point.remove()
        self.point_objects = []

        self.ax.figure.canvas.draw()

    def on_key(self, event):
        if event.key == "d":
            # Delete last clicked point (only if region not complete)
            if self.current_points:
                self.current_points.pop()
                if self.point_objects:
                    self.point_objects[-1].remove()
                    self.point_objects.pop()
                self.ax.figure.canvas.draw()
                print(f"  Deleted last point. Current point count: {len(self.current_points)}")

        elif event.key == "u":
            # Undo last completed region
            if self.regions:
                self.regions.pop()
                if self.polygon_objects:
                    # Remove polygon and any associated text
                    self.polygon_objects[-1].remove()
                    self.polygon_objects.pop()

                # Remove all text objects (region labels) and redraw
                for txt in self.ax.texts[:]:
                    txt.remove()

                # Redraw region labels
                for i, region in enumerate(self.regions):
                    points = np.array(region["points"])
                    center_x = np.mean(points[:, 0])
                    center_y = np.mean(points[:, 1])
                    color_idx = i % len(self.region_colors)
                    color = self.region_colors[color_idx]
                    self.ax.text(
                        center_x,
                        center_y,
                        f"{i + 1}",
                        fontsize=14,
                        fontweight="bold",
                        color=color,
                        ha="center",
                        va="center",
                        zorder=15,
                        bbox=dict(boxstyle="circle", facecolor="white", edgecolor=color, alpha=0.8),
                    )

                self.ax.figure.canvas.draw()
                print(f"  Undid last region. Current region count: {len(self.regions)}")

        elif event.key == "s":
            # Save and quit
            self.save_regions()
            plt.close(self.ax.figure)

        elif event.key == "q":
            # Quit without saving
            print("\nQuitting without saving.")
            plt.close(self.ax.figure)

    def save_regions(self):
        if not self.regions:
            print("\nNo regions to save!")
            return

        output_file = Path(ARGS.output)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Format for saving
        output = {"galaxy": "LMC", "n_regions": len(self.regions), "regions": self.regions}

        with open(output_file, "w") as f:
            json.dump(output, f, indent=2)

        print("\n" + "=" * 70)
        print(f"SAVED {len(self.regions)} REGIONS to {output_file}")
        print("=" * 70)

        for i, region in enumerate(self.regions):
            print(f"\nRegion {i + 1}:")
            print(f"  Domain: log(P) ∈ [{region['x_min']:.3f}, {region['x_max']:.3f}]")
            print(f"  Range:  W_JK ∈ [{region['y_min']:.3f}, {region['y_max']:.3f}]")
            print(f"  Slope estimate: {region['slope_estimate']:.3f}")

        print("\nYou can now use these regions for smart EM initialization.")
        print("=" * 70 + "\n")


# =============================================================================
# Create LMC plot
# =============================================================================
fig, ax = plt.subplots(1, 1, figsize=(10, 10))

# Plot data as scatter points
ax.scatter(
    lmc_valid["log_period"],
    lmc_valid["W_JK"],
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
    "LMC Long Period Variables - Draw Regions for Initialization", fontsize=14, fontweight="bold"
)
ax.grid(True, alpha=0.3)

# Initialize region drawer
region_drawer = RegionDrawer(ax, lmc_valid["log_period"].values, lmc_valid["W_JK"].values)

plt.tight_layout()
plt.show()

# After closing, print summary
if region_drawer.regions:
    print(f"\nFinal count: {len(region_drawer.regions)} regions defined")
else:
    print("\nNo regions were defined")
