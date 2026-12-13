#!/usr/bin/env python3
"""
Generate 300-DPI color Posterior Exceedance Probability P(spatial RR > 1)
GIS maps for Paper 3 (4 panels: M3A-M3D) and Paper 4 (3 panels: M4A-M4C).
Visual QC: 2x bold uniform panel letters (32pt), zero title overlap, prominent North arrows.
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

BASE = os.environ.get("SNU_CTL_BASE", ".")
GPKG = os.environ.get("KOREA_SIGUNGU_GPKG", "data/sigungu_229.gpkg")

shp = gpd.read_file(GPKG)
shp["sig_cd"] = shp["sigungu_cd"].astype(str)
bounds = shp.total_bounds

CMAP_EXC = ListedColormap(["#1B4F72", "#5DADE2", "#EAECEE", "#F5B041", "#B03A2E"])
NORM_EXC = BoundaryNorm([0.0, 0.05, 0.20, 0.80, 0.95, 1.0001], CMAP_EXC.N)

LEGEND_HANDLES = [
    Patch(facecolor="#B03A2E", edgecolor="#444444", lw=0.4, label="Credible high (P >= 0.95)"),
    Patch(facecolor="#F5B041", edgecolor="#444444", lw=0.4, label="Elevated (0.80 - 0.95)"),
    Patch(facecolor="#EAECEE", edgecolor="#444444", lw=0.4, label="Neutral (0.20 - 0.80)"),
    Patch(facecolor="#5DADE2", edgecolor="#444444", lw=0.4, label="Reduced (0.05 - 0.20)"),
    Patch(facecolor="#1B4F72", edgecolor="#444444", lw=0.4, label="Credible low (P <= 0.05)"),
    Patch(facecolor="#BFC9CA", edgecolor="#444444", lw=0.4, label="Non-contiguous (excluded)"),
]

def add_north_scale(ax, b, scale_km=100):
    minx, miny, maxx, maxy = b
    w, h = maxx - minx, maxy - miny
    nx, ny0, ny1 = minx + w * 0.94, miny + h * 0.72, miny + h * 0.89
    ax.annotate("", xy=(nx, ny1), xytext=(nx, ny0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.72,head_length=1.05", lw=3.0, color="#111111"), zorder=10)
    ax.text(nx, ny1 + h * 0.025, "N", ha="center", va="bottom", fontsize=17, fontweight="bold", color="#111111", zorder=10)
    sx0, sy0, sm = minx + w * 0.03, miny + h * 0.04, scale_km * 1000.0
    ax.plot([sx0, sx0 + sm], [sy0, sy0], color="#111111", lw=2.8, solid_capstyle="butt", zorder=10)
    ax.plot([sx0, sx0], [sy0 - h*0.014, sy0 + h*0.014], color="#111111", lw=2.0, zorder=10)
    ax.plot([sx0 + sm, sx0 + sm], [sy0 - h*0.014, sy0 + h*0.014], color="#111111", lw=2.0, zorder=10)
    ax.text(sx0 + sm / 2.0, sy0 + h * 0.022, f"{scale_km} km", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#111111", zorder=10)

def plot_panel(ax, df_sub, title):
    m = shp.merge(df_sub[["sig_cd", "prob_rr_gt1"]], on="sig_cd", how="left")
    m.plot(column="prob_rr_gt1", ax=ax, cmap=CMAP_EXC, norm=NORM_EXC,
           linewidth=0.25, edgecolor="#555555", missing_kwds={"color": "#BFC9CA"})
    n_hot = int((df_sub["prob_rr_gt1"] >= 0.95).sum())
    n_cold = int((df_sub["prob_rr_gt1"] <= 0.05).sum())
    ax.set_axis_off()
    add_north_scale(ax, bounds)
    ax.set_title(f"{title}\n(Hotspots >=0.95: n={n_hot}; Coldspots <=0.05: n={n_cold})", pad=8, fontsize=10.8)

# --- PAPER 3: 4-panel Exceedance Map ---
p3_exc_path = os.path.join(BASE, "07_Paper3_229District_LearningEquity_BYM2/01_결과표/TableS3_P3_Exceedance_223Districts.csv")
exc3 = pd.read_csv(p3_exc_path, dtype={"sig_cd": str})
fig = plt.figure(figsize=(14.4, 14.8), dpi=300)
boxes3 = [
    ("A", [0.055, 0.515, 0.415, 0.375], 0.020, 0.960, "M3A_LibraryLoans",       "M3A: Public Library Loans (BYM2 Spatial RR)"),
    ("B", [0.545, 0.515, 0.415, 0.375], 0.510, 0.960, "M3B_CollegeAdvancement", "M3B: College Advancement (BYM2 Spatial OR)"),
    ("C", [0.055, 0.090, 0.415, 0.375], 0.020, 0.505, "M3C_PAPS_LowFitness",    "M3C: PAPS Grades 4-5 Low-Fitness (21.4M)"),
    ("D", [0.545, 0.090, 0.415, 0.375], 0.510, 0.505, "M3D_AfterSchool",        "M3D: After-School Participation Mirror"),
]
for ltr, rect, lx, ly, out_k, ttl in boxes3:
    ax = fig.add_axes(rect)
    plot_panel(ax, exc3[exc3["outcome"] == out_k], ttl)
    fig.text(lx, ly, ltr, fontsize=32, fontweight="bold", ha="left", va="top", color="#111111")
fig.legend(handles=LEGEND_HANDLES, loc="lower center", ncol=3, frameon=True,
           facecolor="white", edgecolor="#CCCCCC", fontsize=10.0, bbox_to_anchor=(0.5, 0.015))
out3 = os.path.join(BASE, "07_Paper3_229District_LearningEquity_BYM2/02_그림/FigS1_P3_Exceedance_Hotspots_BYM2.png")
fig.savefig(out3, dpi=300)
plt.close(fig)
print("Saved:", out3)

# --- PAPER 4: 3-panel Exceedance Map ---
p4_exc_path = os.path.join(BASE, "08_Paper4_ShadowEducation_NEIS_138k_Weekly_BYM2/01_결과표/TableS4_P4_Exceedance_223Districts.csv")
exc4 = pd.read_csv(p4_exc_path, dtype={"sig_cd": str})
fig = plt.figure(figsize=(18.4, 8.2), dpi=300)
boxes4 = [
    ("A", [0.040, 0.145, 0.285, 0.675], 0.015, 0.960, "M4A_TuitionPrice",             "M4A: Academic Tuition Price (BYM2)"),
    ("B", [0.365, 0.145, 0.285, 0.675], 0.340, 0.960, "M4B_ShadowCapacity_SchoolAge", "M4B: Seat Capacity (Ages 5-19 Offset)"),
    ("C", [0.690, 0.145, 0.285, 0.675], 0.665, 0.960, "M4C_Openings_SchoolAge",       "M4C: 14-Yr Openings (Ages 5-19 Offset)"),
]
for ltr, rect, lx, ly, out_k, ttl in boxes4:
    ax = fig.add_axes(rect)
    plot_panel(ax, exc4[exc4["outcome"] == out_k], ttl)
    fig.text(lx, ly, ltr, fontsize=32, fontweight="bold", ha="left", va="top", color="#111111")
fig.legend(handles=LEGEND_HANDLES, loc="lower center", ncol=3, frameon=True,
           facecolor="white", edgecolor="#CCCCCC", fontsize=10.2, bbox_to_anchor=(0.5, 0.018))
out4 = os.path.join(BASE, "08_Paper4_ShadowEducation_NEIS_138k_Weekly_BYM2/02_그림/FigS1_P4_Exceedance_Hotspots_BYM2.png")
fig.savefig(out4, dpi=300)
plt.close(fig)
print("Saved:", out4)
