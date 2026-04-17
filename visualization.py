import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import cv2
 
# Global Style
BG      = "#0a0f0a"
SURFACE = "#111811"
BORDER  = "#1e2e1e"
GREEN   = "#4ade80"
GREEN2  = "#166534"
YELLOW  = "#fbbf24"
RED     = "#f87171"
TEXT    = "#e2e8e2"
MUTED   = "#6b7d6b"
 
plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    SURFACE,
    "axes.edgecolor":    BORDER,
    "axes.labelcolor":   MUTED,
    "text.color":        TEXT,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "grid.color":        BORDER,
    "font.family":       "monospace",
    "font.size":         9,
})
 
 
# Pipeline Figure
 
def create_analysis_figure(img_rgb, enhanced_bgr, leaf_overlay, spot_overlay, gray, spot_mask):

    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
 
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(wspace=0.05, hspace=0.35, left=0.02, right=0.98, top=0.92, bottom=0.04)
 
    panels = [
        (img_rgb,       "Original",           "gray"),
        (enhanced_rgb,  "CLAHE Enhanced",      "gray"),
        (gray,          "Grayscale",           "gray"),
        (leaf_overlay,  "Leaf Segmentation",   "gray"),
        (spot_overlay,  "Disease Spots",       "gray"),
        (spot_mask,     "Spot Mask (Binary)",  "RdYlGn"),
    ]
 
    for ax, (img, title, _cmap) in zip(axes.ravel(), panels):
        if len(img.shape) == 2:
            ax.imshow(img, cmap="Greys_r", vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(title, color=GREEN, fontsize=8.5, fontweight="bold",
                     fontfamily="monospace", pad=5)
        ax.axis("off")
 
        # Subtle border
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
            spine.set_linewidth(1)
            spine.set_visible(True)
 
    fig.suptitle("Visual Processing Pipeline", color=TEXT, fontsize=11,
                 fontfamily="monospace", fontweight="bold", y=0.97)
    return fig
 
 
# Feature Radar
 
def create_feature_radar(features: dict):

    labels_map = {
        "hsv_s_mean":       "Saturation",
        "hsv_v_mean":       "Brightness",
        "glcm_contrast":    "Contrast",
        "glcm_homogeneity": "Homogeneity",
        "glcm_energy":      "Energy",
        "spot_density":     "Spot Density",
        "avg_circularity":  "Circularity",
    }
 
    keys   = list(labels_map.keys())
    labels = list(labels_map.values())
    values = [min(max(features.get(k, 0.0), 0.0), 1.0) for k in keys]
 
    N = len(labels)
    
    angles_base   = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_base   = values                              # length N
    angles_closed = angles_base + [angles_base[0]]     # length N+1
    values_closed = values_base + [values_base[0]]     # length N+1
 
    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(SURFACE)
 
    # Grid rings
    for r in [0.25, 0.5, 0.75, 1.0]:
        ax.plot(np.linspace(0, 2*np.pi, 200), [r]*200,
                color=BORDER, linewidth=0.8, zorder=0)
 
    # Spokes
    for angle in angles_base:
        ax.plot([angle, angle], [0, 1], color=BORDER, linewidth=0.8, zorder=0)
 
    ax.fill(angles_closed, values_closed, color=GREEN2, alpha=0.45, zorder=2)
    ax.plot(angles_closed, values_closed, color=GREEN, linewidth=2, zorder=3)
    ax.scatter(angles_base, values_base, color=GREEN, s=40, zorder=4, edgecolors=BG, linewidths=1.5)
 
    ax.set_xticks(angles_base)
    ax.set_xticklabels(labels, color=TEXT, fontsize=8, fontfamily="monospace")
    ax.set_yticks([])
    ax.set_ylim(0, 1)
    ax.spines["polar"].set_color(BORDER)
 
    fig.suptitle("Feature Radar", color=TEXT, fontsize=10, fontfamily="monospace",
                 fontweight="bold", y=1.02)
    return fig
 
 
# Severity Gauge
 
def create_severity_gauge(severity: float):

    fig, ax = plt.subplots(figsize=(5, 3.2))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")
 
    # Draw arc segments
    seg_colors = [
        (0,   20,  "#22c55e"),   # healthy
        (20,  45,  "#fbbf24"),   # mild
        (45,  70,  "#f97316"),   # moderate
        (70,  100, "#ef4444"),   # severe
    ]
 
    from matplotlib.patches import Wedge
    for lo, hi, color in seg_colors:
        theta1 = 180 - (lo / 100) * 180
        theta2 = 180 - (hi / 100) * 180
        wedge = Wedge((0, 0), 1.0, theta2, theta1, width=0.28,
                      facecolor=color, alpha=0.85, edgecolor=BG, linewidth=2)
        ax.add_patch(wedge)
 
    # Needle
    needle_angle = np.radians(180 - (severity / 100) * 180)
    nx = 0.72 * np.cos(needle_angle)
    ny = 0.72 * np.sin(needle_angle)
    ax.annotate("", xy=(nx, ny), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=2.5,
                                mutation_scale=18))
 
    # Center dot
    circle = plt.Circle((0, 0), 0.06, color=TEXT, zorder=10)
    ax.add_patch(circle)
 
    # Labels
    color_now = (
        "#22c55e" if severity < 20 else
        "#fbbf24" if severity < 45 else
        "#f97316" if severity < 70 else
        "#ef4444"
    )
    ax.text(0, -0.22, f"{severity:.0f}%", ha="center", va="center",
            fontsize=22, fontweight="bold", color=color_now, fontfamily="monospace")
    ax.text(0, -0.45, "Disease Severity", ha="center", va="center",
            fontsize=8, color=MUTED, fontfamily="monospace")
 
    ax.text(-1.05, -0.05, "0", ha="center", va="center", fontsize=7, color=MUTED)
    ax.text( 1.05, -0.05, "100", ha="center", va="center", fontsize=7, color=MUTED)
 
    # Legend
    leg_items = [
        mpatches.Patch(color="#22c55e", label="Healthy"),
        mpatches.Patch(color="#fbbf24", label="Mild"),
        mpatches.Patch(color="#f97316", label="Moderate"),
        mpatches.Patch(color="#ef4444", label="Severe"),
    ]
    ax.legend(handles=leg_items, loc="lower center", ncol=4,
              fontsize=7, framealpha=0, labelcolor=TEXT,
              handlelength=1, handleheight=0.8,
              bbox_to_anchor=(0.5, -0.62))
 
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.7, 1.1)
    return fig
 