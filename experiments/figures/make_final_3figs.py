"""Generate final publication-grade IEEE Access figures:
1. measured_lollipop_bars.pdf (VI.A: 4x2 horizontal lollipop + width bar chart)
2. sim_timeseries_case.pdf    (VI.B: 4x1 simulated greenhouse time-series interval bands)
3. shape_dumbbell.pdf         (VI.C: 4x2 horizontal dumbbell chart, Sym -> Asym)
"""

from pathlib import Path as _ReleasePath
import sys as _release_sys
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1]))
from _paths import code_path, data_path
import os
import json
os.environ["MPLCONFIGDIR"] = "/tmp/rescp_mpl_cache"

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT_DIR = Path(str(data_path('generated_figures', '')))
OUT_DIR.mkdir(parents=True, exist_ok=True)
VERIFIED = Path(str(data_path('tables_data', '')))
EXP_BASE = Path(str(data_path('base', '')))

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 8.5,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "swcp": "#595959",
    "aci": "#0072B2",
    "nexcp": "#009E73",
    "dtaci": "#CC79A7",
    "rescp": "#D55E00",
    "spci": "#7A5195",
}


def style_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")
    ax.tick_params(width=0.6, length=3, colors="#333333")
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#E6E9EC", linewidth=0.5)


# ==============================================================================
# FIG A (VI.A): 4x2 Horizontal Lollipop (Coverage) + Bar (Width)
# ==============================================================================
def make_fig_A():
    df = pd.read_csv(VERIFIED / "measured_summary.csv")
    order = ["rescp", "spci", "swcp", "aci", "nexcp", "dtaci"]
    labels = ["ResCP", "SPCI", "SWCP", "ACI", "Time-decay CP", "DtACI"]
    y_pos = np.arange(len(order))[::-1]

    fig, axes = plt.subplots(4, 2, figsize=(7.16, 6.75), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.975, bottom=0.065, top=0.945, wspace=0.14, hspace=0.46)

    row_specs = [
        ("kangwon", "T", "(a) Korea — Temperature", "°C", (85.5, 93.6), (0, 3.95)),
        ("agc1_ref", "T", "(b) Netherlands — Temperature", "°C", (85.5, 93.6), (0, 3.95)),
        ("kangwon", "RH", "(c) Korea — Relative humidity", "%p", (85.5, 93.6), (0, 13.0)),
        ("agc1_ref", "RH", "(d) Netherlands — Relative humidity", "%p", (85.5, 93.6), (0, 13.0)),
    ]

    for r_idx, (cond, tgt, row_title, unit, clim, wlim) in enumerate(row_specs):
        ax_c, ax_w = axes[r_idx, 0], axes[r_idx, 1]
        sub = df[(df.condition == cond) & (df.target == tgt)].set_index("method")
        style_ax(ax_c, "x")
        style_ax(ax_w, "x")

        ax_c.axvspan(90.0, clim[1], color="#EAF4F0", alpha=0.8, zorder=0)
        ax_c.axvline(90.0, color="#2D6A4F", ls=(0, (4, 3)), lw=0.95, zorder=1)

        for yi, m in zip(y_pos, order):
            row = sub.loc[m]
            cov = float(row["cov"])
            unb = float(row["unb"])
            w = float(row["width_fin"])
            col = COLORS[m]
            lw = 2.2 if m == "rescp" else 1.4

            ax_c.hlines(yi, clim[0], cov, color=col, lw=lw, alpha=0.85, zorder=2)
            ax_c.scatter(cov, yi, s=48 if m == "rescp" else 36, color=col, edgecolor="white", lw=0.65, zorder=4)
            ax_c.text(cov + 0.16, yi, f"{cov:.1f}%", va="center", ha="left", fontsize=7.3,
                      fontweight="bold" if m == "rescp" else "normal", color="#222222")

            w_off = 0.07 if tgt == "T" else 0.22
            if unb == 0.0:
                ax_w.barh(yi, w, height=0.50, color=col, alpha=0.84 if m == "rescp" else 0.58, edgecolor="none", zorder=2)
                ax_w.text(w + w_off, yi, f"{w:.2f}", va="center", ha="left", fontsize=7.3,
                          fontweight="bold" if m == "rescp" else "normal", color="#222222")
            else:
                ax_w.barh(yi, w, height=0.50, facecolor="none", edgecolor=col, hatch="///", lw=0.95, zorder=2)
                ax_w.text(w + w_off, yi, f"{w:.2f}*", va="center", ha="left", fontsize=7.3, color="#555555")

        ax_c.set_xlim(*clim)
        ax_w.set_xlim(*wlim)
        ax_c.set_yticks(y_pos)
        ax_c.set_yticklabels(labels)
        ax_c.set_ylim(-0.65, len(order) - 0.35)
        ax_c.set_title(row_title, loc="left", fontweight="bold", pad=4, color="#1A1A1A")
        ax_w.set_title(f"Mean interval width, {unit}", loc="left", fontweight="normal", pad=4, color="#444444", fontsize=8.4)

    axes[3, 0].set_xlabel("Empirical coverage (%)")
    axes[3, 1].set_xlabel("Mean interval width (°C for temp., %p for RH)")

    fig.savefig(OUT_DIR / "measured_lollipop_bars.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "measured_lollipop_bars.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ==============================================================================
# FIG B (VI.B): 4x1 Simulated Greenhouse Time-Series Interval Bands
# ==============================================================================
def make_fig_B():
    f = pd.read_parquet(EXP_BASE / "intervals/2011_11-09_combined_2/lgbm/seed0/RH/raw.parquet")
    from mod6_sym_asym_experiment import replay_mod6
    import torch
    torch.set_num_threads(1)
    predictions = pd.read_parquet(EXP_BASE / "predictions/2011_11-09_combined_2/lgbm/seed0/pred.parquet")
    params = json.loads(data_path("additional/phase2_mod6/mod6_selected_params.json").read_text())
    gamma = params["sim_baseline|lgbm|RH"]["gamma"]
    asym = replay_mod6(predictions, "RH", pd.Timestamp("2011-11-02"),
                       [{"name": "aci_asym", "kind": "aci_asym", "gamma": gamma}])
    f = f.merge(asym[["ts", "aci_asym_lo", "aci_asym_hi"]], on="ts", validate="one_to_one")
    f["ts"] = pd.to_datetime(f["ts"])
    change = pd.Timestamp("2011-11-09 00:00:00")
    sub = f[(f["ts"] >= change - pd.Timedelta(days=1)) & (f["ts"] <= change + pd.Timedelta(days=4))].copy()
    sub["day"] = (sub["ts"] - change) / pd.Timedelta(days=1)

    fig, axes = plt.subplots(4, 1, figsize=(7.16, 6.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.095, top=0.895, hspace=0.28)

    panels = [
        (axes[0], "swcp", "(a) SWCP", COLORS["swcp"]),
        (axes[1], "aci", "(b) ACI", COLORS["aci"]),
        (axes[2], "aci_asym", "(c) ACI-asym", "#4D9221"),
        (axes[3], "rescp", "(d) ResCP", COLORS["rescp"]),
    ]

    for ax, m, title_prefix, col in panels:
        style_ax(ax, "y")
        x = sub["day"].to_numpy()
        y = sub["y"].to_numpy()
        lo = sub[f"{m}_lo"].to_numpy()
        hi = sub[f"{m}_hi"].to_numpy()
        miss = (y < lo) | (y > hi)
        post = x >= 0
        cov_post = (1.0 - miss[post].mean()) * 100.0
        w_post = (hi[post] - lo[post]).mean()

        ax.axvspan(0, 4, color="#F7F8FA", zorder=0)
        ax.fill_between(x, lo, hi, color=col, alpha=0.22, edgecolor="none", zorder=1)
        ax.plot(x, lo, color=col, lw=0.65, alpha=0.72, zorder=2)
        ax.plot(x, hi, color=col, lw=0.65, alpha=0.72, zorder=2)
        ax.plot(x, y, color="#1F2937", lw=0.92, zorder=3)
        ax.scatter(x[miss], y[miss], s=14, color="#DC2626", edgecolor="white", lw=0.3, zorder=5)
        ax.axvline(0, color="#111827", ls="--", lw=1.0, zorder=4)

        ax.set_title(
            f"{title_prefix}  —  Post-change 4-day coverage {cov_post:.1f}%, width {w_post:.1f}%p",
            loc="left", fontsize=8.8, fontweight="bold", color="#1A1A1A", pad=4,
        )
        ax.set_ylabel("RH (%)")
        ax.set_ylim(64, 98.5)
        ax.set_xlim(-1.0, 4.0)
        ax.set_yticks([70, 80, 90])

    axes[0].text(0.06, 96.8, "Setting change", fontsize=7.6, color="#111827", fontweight="bold", va="top")
    axes[3].set_xlabel("Days from control setting change")

    handles = [
        Line2D([0], [0], color="#1F2937", lw=1.1, label="Actual 1-h max RH"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#888888", alpha=0.26, label="90% prediction interval"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#DC2626", markeredgecolor="white",
               markeredgewidth=0.4, markersize=5.5, label="Missed observation"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.985), ncol=3, frameon=False, fontsize=8.0)

    fig.savefig(OUT_DIR / "sim_timeseries_case.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "sim_timeseries_case.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ==============================================================================
# FIG C (VI.C): 4x2 Horizontal Dumbbell Plot (Symmetric -> Asymmetric)
# ==============================================================================
def make_fig_C():
    # Verified numbers from shape_comparison.csv
    specs = [
        ("(a) First 7 days — Temperature", "°C", (77.5, 93.2), (1.95, 3.65), [
            ("ACI", "aci", (88.33, 88.80), (2.96, 2.58)),
            ("ResCP", "rescp", (86.34, 84.85), (2.69, 2.29)),
            ("Time-decay CP", "nexcp", (89.92, 84.64), (3.27, 2.33)),
            ("SWCP", "swcp", (79.66, 80.49), (2.39, 2.23)),
        ], "aci"),
        ("(b) Next 21 days — Temperature", "°C", (77.5, 93.2), (1.95, 3.65), [
            ("ACI", "aci", (89.95, 89.79), (3.03, 2.54)),
            ("ResCP", "rescp", (90.83, 90.01), (2.91, 2.38)),
            ("Time-decay CP", "nexcp", (90.83, 89.07), (3.19, 2.40)),
            ("SWCP", "swcp", (89.54, 89.45), (2.95, 2.43)),
        ], "rescp"),
        ("(c) First 7 days — Relative humidity", "%p", (62.5, 95.5), (4.0, 10.6), [
            ("ACI", "aci", (85.62, 88.59), (8.31, 5.72)),
            ("ResCP", "rescp", (85.17, 86.27), (7.64, 5.05)),
            ("Time-decay CP", "nexcp", (84.43, 82.07), (8.09, 5.25)),
            ("SWCP", "swcp", (65.49, 70.43), (5.49, 4.72)),
        ], "aci"),
        ("(d) Next 21 days — Relative humidity", "%p", (62.5, 95.5), (4.0, 10.6), [
            ("ACI", "aci", (90.69, 89.02), (9.40, 5.60)),
            ("ResCP", "rescp", (90.73, 89.46), (8.72, 5.08)),
            ("Time-decay CP", "nexcp", (89.53, 88.25), (9.09, 5.36)),
            ("SWCP", "swcp", (87.87, 88.61), (8.60, 5.48)),
        ], "rescp"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(7.16, 6.2), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.975, bottom=0.07, top=0.915, wspace=0.14, hspace=0.50)

    y_pos = np.arange(4)[::-1]
    for r_idx, (title, unit, clim, wlim, rdata, focus_key) in enumerate(specs):
        ax_c, ax_w = axes[r_idx, 0], axes[r_idx, 1]
        style_ax(ax_c, "x")
        style_ax(ax_w, "x")
        ax_c.axvspan(90.0, clim[1], color="#EAF4F0", alpha=0.8, zorder=0)
        ax_c.axvline(90.0, color="#2D6A4F", ls=(0, (4, 3)), lw=0.95, zorder=1)

        for yi, (name, key, (sc, ac), (sw, aw)) in zip(y_pos, rdata):
            col = COLORS[key]
            is_f = (key == focus_key)
            lw = 2.2 if is_f else 1.5

            # Coverage dumbbell
            ax_c.plot([sc, ac], [yi, yi], color=col, lw=lw, alpha=0.85, zorder=2)
            ax_c.scatter(sc, yi, s=44, facecolor="white", edgecolor=col, lw=1.3, zorder=4)
            ax_c.scatter(ac, yi, s=54 if is_f else 44, facecolor=col, edgecolor="white", lw=0.7, zorder=5)
            dc = ac - sc
            c_off = 0.32 if unit == "°C" else 0.72
            ax_c.text(max(sc, ac) + c_off, yi, f"{dc:+.1f}", va="center", ha="left", fontsize=7.3,
                      fontweight="bold" if is_f else "normal",
                      color="#0F766E" if dc >= 0 else "#B91C1C")

            # Width dumbbell
            ax_w.plot([sw, aw], [yi, yi], color=col, lw=lw, alpha=0.85, zorder=2)
            ax_w.scatter(sw, yi, s=44, facecolor="white", edgecolor=col, lw=1.3, zorder=4)
            ax_w.scatter(aw, yi, s=54 if is_f else 44, facecolor=col, edgecolor="white", lw=0.7, zorder=5)
            dw = aw - sw
            w_off = 0.05 if unit == "°C" else 0.17
            ax_w.text(max(sw, aw) + w_off, yi, f"{dw:+.2f}", va="center", ha="left", fontsize=7.3,
                      fontweight="bold" if is_f else "normal", color="#0F766E")

        ax_c.set_xlim(*clim)
        ax_w.set_xlim(*wlim)
        ax_c.set_yticks(y_pos)
        ax_c.set_yticklabels([r[0] for r in rdata])
        ax_c.set_ylim(-0.6, 3.6)
        ax_c.set_title(title, loc="left", fontweight="bold", pad=4, color="#1A1A1A")
        ax_w.set_title(f"Mean interval width, {unit}", loc="left", fontweight="normal", pad=4, color="#444444", fontsize=8.4)

    axes[3, 0].set_xlabel("Empirical coverage (%)")
    axes[3, 1].set_xlabel("Mean interval width (°C for temp., %p for RH)")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#333333",
               markeredgewidth=1.3, markersize=6, label="Symmetric interval"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#333333", markeredgecolor="white",
               markersize=6.5, label="Asymmetric interval"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.985), ncol=2, frameon=False, fontsize=8.0)

    fig.savefig(OUT_DIR / "shape_dumbbell.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "shape_dumbbell.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    make_fig_A()
    make_fig_B()
    make_fig_C()
    print("All 3 final figures generated!")
