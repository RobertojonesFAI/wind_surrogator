#!/usr/bin/env python3
"""Generate publication-quality summary figures for the worldwide b3 scaling
and Big Southern Butte WindNinja benchmark results.

All numbers come verbatim from Borah evaluation logs (`eval_test_b3` on the
common 3,572-case b3 test split, and the 24-event Big Southern Butte benchmark).

Usage:
    python3 tools/make_result_figures.py
    # or without installing matplotlib globally:
    uv run --no-project --with matplotlib --with numpy python3 tools/make_result_figures.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"

# Colorblind-safe palette (Okabe-Ito inspired)
NAVY = "#1b4965"
BLUE = "#2b7bba"
TEAL = "#009e73"
ORANGE = "#e69f00"
RED = "#d55e00"
SLATE = "#5c6b73"
LIGHT_GRID = "#d9e2ec"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#4a5568",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, color=LIGHT_GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def make_bsb_windninja_figure() -> Path:
    """Big Southern Butte field benchmark: speed-accuracy Pareto + zone breakdown."""
    fig, axes = plt.subplots(
        1, 3, figsize=(16.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.32]}
    )

    # Panel A & B: Pareto frontiers (All stations vs Lee-side rotor stations)
    # (label, median_s, mean_s_opt, rmse_all, rmse_lee, color, marker, size, offsets_all, offsets_lee)
    models = [
        (
            "wind_surrogator b2\n(1 L40S GPU)",
            0.683,
            None,
            4.592,
            4.325,
            NAVY,
            "o",
            105,
            (6, -25),
            (8, -21),
        ),
        (
            "wind_surrogator b3\n(1 L40S GPU)",
            0.635,
            None,
            4.656,
            4.400,
            TEAL,
            "^",
            105,
            (8, 8),
            (8, 8),
        ),
        (
            "wind_surrogator\n(8 CPU threads)",
            14.20,
            21.22,
            4.656,
            4.400,
            BLUE,
            "s",
            85,
            (-6, -30),
            (-6, -28),
        ),
        (
            "WindNinja-COM\n(24 CPUs)",
            43.0,
            None,
            5.242,
            5.614,
            ORANGE,
            "P",
            105,
            (-32, 12),
            (-34, -28),
        ),
        (
            "WindNinja-CFD\n(NinjaFOAM, 24 CPUs)",
            109.50,
            195.26,
            4.571,
            4.694,
            RED,
            "D",
            95,
            (-52, 16),
            (-64, 15),
        ),
    ]

    for ax, is_lee, title, ylim in [
        (axes[0], False, "A. Runtime vs. RMSE — All stations (n = 908)", (4.15, 5.65)),
        (axes[1], True, "B. Runtime vs. RMSE — Lee / rotor zone (n = 341)", (3.92, 5.95)),
    ]:
        _clean_axes(ax)
        for label, med_s, mean_s, r_all, r_lee, col, mk, sz, off_a, off_l in models:
            y = r_lee if is_lee else r_all
            if mean_s is not None:
                ax.plot(
                    [med_s, mean_s],
                    [y, y],
                    color=col,
                    linestyle=":",
                    linewidth=1.5,
                    alpha=0.8,
                    zorder=2,
                )
                ax.scatter([mean_s], [y], color=col, marker=mk, s=sz * 0.45, alpha=0.55, zorder=3)
            ax.scatter(
                [med_s],
                [y],
                color=col,
                marker=mk,
                s=sz,
                edgecolor="white",
                linewidth=0.8,
                zorder=4,
            )
            off = off_l if is_lee else off_a
            ax.annotate(
                label,
                (med_s, y),
                xytext=off,
                textcoords="offset points",
                fontsize=8.2,
                color="#1f2937",
                fontweight="bold" if col in (NAVY, TEAL, RED) else "normal",
                zorder=5,
            )

        ax.set_xscale("log")
        ax.set_xlim(0.32, 340)
        ax.set_ylim(*ylim)
        ax.set_xticks([0.5, 1, 5, 15, 50, 100, 200])
        ax.get_xaxis().set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Wall time per 20 × 20 km run (s, log scale)")
        ax.set_ylabel("3 m wind speed RMSE (m/s)")
        ax.set_title(title, pad=10)

        # Highlight target corner
        ax.text(
            0.03,
            0.04,
            "← Faster & more accurate",
            transform=ax.transAxes,
            fontsize=8.3,
            color=TEAL,
            fontweight="bold",
        )

    # Speedup annotation arrows
    axes[0].annotate(
        "160–172× faster (median)\nmatching CFD accuracy",
        xy=(0.66, 4.74),
        xytext=(0.43, 5.26),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2, connectionstyle="arc3,rad=0.14"),
        fontsize=8.1,
        color=NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef6fb", ec=NAVY, lw=0.7),
    )
    axes[1].annotate(
        "−23% lee RMSE vs. COM\n−8% lee RMSE vs. CFD",
        xy=(0.66, 4.49),
        xytext=(0.43, 5.42),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2, connectionstyle="arc3,rad=0.14"),
        fontsize=8.2,
        color="#006b4e",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfbf5", ec=TEAL, lw=0.7),
    )

    # Panel C: Topographic zone breakdown
    ax_c = axes[2]
    _clean_axes(ax_c)
    zones = ["All\n(908)", "Lee\n(341)", "Ridgetop\n(96)", "Windward\n(317)", "Plain\n(154)"]
    wn_com = [5.242, 5.614, 7.732, 4.754, 2.901]
    wn_cfd = [4.571, 4.694, 6.978, 4.265, 2.570]
    sur_b2 = [4.592, 4.325, 6.328, 4.921, 2.845]
    sur_b3 = [4.656, 4.400, 6.398, 4.989, 2.864]

    x = np.arange(len(zones))
    w = 0.20
    b1 = ax_c.bar(x - 1.5 * w, wn_com, w, label="WindNinja-COM", color=ORANGE, edgecolor="white", zorder=3)
    b2 = ax_c.bar(x - 0.5 * w, wn_cfd, w, label="WindNinja-CFD", color=RED, edgecolor="white", zorder=3)
    b3 = ax_c.bar(x + 0.5 * w, sur_b2, w, label="Surrogate b2", color=NAVY, edgecolor="white", zorder=3)
    b4 = ax_c.bar(x + 1.5 * w, sur_b3, w, label="Surrogate b3", color=TEAL, edgecolor="white", zorder=3)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.09,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
                color="#1f2937",
            )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(zones)
    ax_c.set_ylim(0, 9.0)
    ax_c.set_ylabel("3 m wind speed RMSE (m/s)")
    ax_c.set_title("C. RMSE by topographic zone (24 events)", pad=10)
    ax_c.legend(loc="upper right", ncol=2, frameon=True)

    fig.suptitle(
        "Big Southern Butte Out-of-Sample Field Benchmark (56 3 m anemometers, 20 × 20 km at 50 m)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Dotted horizontal bars in A–B connect median (solid) to mean (translucent) wall times (WindNinja-CFD: 109.5 s median / 195.3 s mean).",
        ha="center",
        fontsize=8.3,
        color=SLATE,
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])
    out = OUT_DIR / "bsb_windninja_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_b3_scaling_figure() -> Path:
    """Dataset scaling b1 -> b2 -> b3 on common 3,572-case test split + relief breakdown."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    train_k = np.array([24.598, 31.645, 66.375])
    xtick_labels = ["24.6k\n(b1)", "31.6k\n(b2)", "66.4k\n(b3)"]

    # Panel A: Test loss scaling (all, steady, median)
    ax = axes[0]
    _clean_axes(ax)
    loss_all = [0.0614, 0.0577, 0.0501]
    loss_steady = [0.0369, 0.0341, 0.0290]
    loss_med = [0.0080, 0.0068, 0.0055]

    ax.plot(train_k, loss_all, "-o", color=NAVY, lw=2.2, ms=7.5, label="All cases (best.pt, n=3,572)", zorder=4)
    ax.plot(train_k, loss_steady, "-s", color=BLUE, lw=2.2, ms=7, label="Steady cases (best.pt, n=3,217)", zorder=4)
    ax.plot(train_k, loss_med, "--^", color=TEAL, lw=2.0, ms=7, label="Median case (last.pt)", zorder=4)

    for x, ya, ys, ym in zip(train_k, loss_all, loss_steady, loss_med):
        ax.annotate(f"{ya:.4f}", (x, ya), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=NAVY, fontweight="bold")
        ax.annotate(f"{ys:.4f}", (x, ys), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=BLUE, fontweight="bold")
        ax.annotate(f"{ym:.4f}", (x, ym), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.3, color=TEAL, fontweight="bold")

    ax.annotate("−13.2% vs b2", (66.375, 0.0501), xytext=(-46, -20), textcoords="offset points", fontsize=8.2, color=NAVY, fontweight="bold")
    ax.annotate("−15.0% (skill 0.972)", (66.375, 0.0290), xytext=(-76, -18), textcoords="offset points", fontsize=8.0, color=BLUE)
    ax.annotate("−19.1%", (66.375, 0.0055), xytext=(-30, -15), textcoords="offset points", fontsize=8.0, color=TEAL)

    ax.set_xticks(train_k)
    ax.set_xticklabels(xtick_labels)
    ax.set_xlim(18, 74)
    ax.set_ylim(0, 0.075)
    ax.set_xlabel("Training cases (300 epochs on one L40S GPU)")
    ax.set_ylabel("Normalised MSE loss")
    ax.set_title("A. Test loss scaling (common b3 split)", pad=10)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel B: 10 m u RMSE & Recirculation IoU
    ax = axes[1]
    _clean_axes(ax)
    u10_all = [8.7, 8.4, 7.8]  # b1 best, b2 last, b3 last (% of U_in)
    u10_steady = [7.8, 7.3, 6.9]
    iou_all = [0.765, 0.773, 0.790]
    iou_steady = [0.775, 0.785, 0.801]

    l1 = ax.plot(train_k, u10_all, "-o", color=NAVY, lw=2.2, ms=7.5, label="10 m u RMSE — all (%)", zorder=4)
    l2 = ax.plot(train_k, u10_steady, "--s", color=BLUE, lw=2.0, ms=6.8, label="10 m u RMSE — steady (%)", zorder=4)
    for x, ya, ys in zip(train_k, u10_all, u10_steady):
        y_off_a = -16 if x > 50 else 8
        y_off_s = 8 if x < 30 else -15
        ax.annotate(f"{ya:.1f}%", (x, ya), xytext=(0, y_off_a), textcoords="offset points", ha="center", fontsize=8.4, color=NAVY, fontweight="bold")
        ax.annotate(f"{ys:.1f}%", (x, ys), xytext=(0, y_off_s), textcoords="offset points", ha="center", fontsize=8.4, color=BLUE, fontweight="bold")

    ax.set_xticks(train_k)
    ax.set_xticklabels(xtick_labels)
    ax.set_xlim(18, 74)
    ax.set_ylim(5.8, 9.8)
    ax.set_xlabel("Training cases (300 epochs)")
    ax.set_ylabel("10 m u / U_in RMSE (%)", color=NAVY)
    ax.tick_params(axis="y", colors=NAVY)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(train_k, iou_all, "-^", color=TEAL, lw=2.2, ms=7.5, label="10 m rotor IoU — all", zorder=4)
    l4 = ax2.plot(train_k, iou_steady, ":D", color="#006b4e", lw=1.8, ms=6.0, label="10 m rotor IoU — steady", zorder=4)
    for x, ia, is_ in zip(train_k, iou_all, iou_steady):
        off_ia = (0, -15) if x < 30 else ((18, -3) if x < 50 else (-22, 6))
        ax2.annotate(f"{ia:.3f}", (x, ia), xytext=off_ia, textcoords="offset points", ha="center", fontsize=8.2, color=TEAL, fontweight="bold")
        if x > 50:
            ax2.annotate(f"{is_:.3f}", (x, is_), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.2, color="#006b4e", fontweight="bold")
    ax2.set_ylim(0.73, 0.828)
    ax2.set_ylabel("10 m recirculation (rotor) IoU", color=TEAL)
    ax2.tick_params(axis="y", colors=TEAL)

    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.8)
    ax.set_title("B. 10 m speed error & rotor IoU", pad=10)

    # Panel C: Relief breakdown on b3_e300 (best.pt)
    ax = axes[2]
    _clean_axes(ax)
    bins = ["0–150\n(68)", "150–400\n(229)", "400–800\n(884)", "800–1500\n(1,297)", "1500–2500\n(887)", ">2500\n(207)"]
    u10_rel = [1.8, 3.3, 4.8, 6.5, 11.1, 14.3]
    iou_rel = [0.707, 0.779, 0.797, 0.804, 0.778, 0.751]

    xb = np.arange(len(bins))
    bars = ax.bar(xb, u10_rel, width=0.58, color=BLUE, alpha=0.88, edgecolor="white", label="10 m u RMSE (%)", zorder=3)
    for idx_b, (bar, v) in enumerate(zip(bars, u10_rel)):
        if idx_b == 4:
            ax.text(bar.get_x() + bar.get_width() / 2.0, v - 1.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, color="white", fontweight="bold", zorder=6)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, color=NAVY, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(bins, fontsize=8.2)
    ax.set_ylim(0, 17.5)
    ax.set_xlabel("Terrain relief class, m (n test cases)")
    ax.set_ylabel("10 m u / U_in RMSE (%)", color=NAVY)
    ax.tick_params(axis="y", colors=NAVY)

    ax3 = ax.twinx()
    ax3.spines["top"].set_visible(False)
    l_iou = ax3.plot(xb, iou_rel, "-o", color=TEAL, lw=2.2, ms=6.8, label="10 m rotor IoU", zorder=5)
    for xi, v in zip(xb, iou_rel):
        off_y = 9 if xi != 5 else -15
        col_txt = "white" if xi == 5 else "#006b4e"
        ax3.annotate(f"{v:.2f}", (xi, v), xytext=(0, off_y), textcoords="offset points", ha="center", fontsize=8.1, color=col_txt, fontweight="bold", zorder=6)
    ax3.set_ylim(0.55, 0.88)
    ax3.set_ylabel("10 m recirculation IoU", color=TEAL)
    ax3.tick_params(axis="y", colors=TEAL)

    ax.set_title("C. b3_e300 error & rotor IoU by relief", pad=10)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=8.0)

    fig.suptitle(
        "Worldwide Model Dataset Scaling (Evaluated on Common b3 Test Split, n = 3,572 Unseen Cases)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    out = OUT_DIR / "b3_scaling.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_b3_sites_and_heights_figure() -> Path:
    """Vertical height profile + held-out flying/campaign sites on b3 test split."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Vertical profile (evenly spaced height levels for clarity)
    ax = axes[0]
    _clean_axes(ax)
    heights = ["10 m", "50 m", "100 m", "200 m", "400 m"]
    y_pos = np.arange(len(heights))
    u_all = [8.0, 6.8, 6.5, 6.3, 6.1]
    u_steady = [7.1, 5.9, 5.7, 5.4, 5.1]
    w_all = [4.1, 2.9, 2.5, 2.3, 2.2]
    iou_h = [0.783, 0.753, 0.721, 0.671, 0.591]

    l1 = ax.plot(u_all, y_pos, "-o", color=NAVY, lw=2.3, ms=7.5, label="u RMSE — all (%)", zorder=4)
    l2 = ax.plot(u_steady, y_pos, "--s", color=BLUE, lw=2.0, ms=6.8, label="u RMSE — steady (%)", zorder=4)
    l3 = ax.plot(w_all, y_pos, "-^", color=ORANGE, lw=2.1, ms=7.0, label="w RMSE — all (%)", zorder=4)

    for yp, ua, us, wa in zip(y_pos, u_all, u_steady, w_all):
        ax.annotate(f"{ua:.1f}%", (ua, yp), xytext=(7, -3), textcoords="offset points", fontsize=8.2, color=NAVY, fontweight="bold")
        ax.annotate(f"{wa:.1f}%", (wa, yp), xytext=(-31, -3), textcoords="offset points", fontsize=8.2, color="#b37400", fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(heights)
    ax.set_xlim(0.5, 16.2)
    ax.set_ylim(-0.4, 4.45)
    ax.set_xlabel("Normalised velocity RMSE (% of U_in)")
    ax.set_ylabel("Height above ground (AGL)")

    ax_top = ax.twiny()
    ax_top.spines["right"].set_visible(False)
    l4 = ax_top.plot(iou_h, y_pos, ":D", color=TEAL, lw=2.2, ms=6.8, label="Recirc. IoU (top axis)", zorder=3)
    for yp, iv in zip(y_pos, iou_h):
        ax_top.annotate(f"{iv:.2f}", (iv, yp), xytext=(8, -3), textcoords="offset points", fontsize=8.1, color="#006b4e", fontweight="bold")
    ax_top.set_xlim(0.15, 1.02)
    ax_top.set_xlabel("Recirculation (rotor) IoU", color=TEAL)
    ax_top.tick_params(axis="x", colors=TEAL)

    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.8)
    ax.set_title("A. Vertical profile (b3_e300 best.pt, n = 3,572)", pad=28)

    # Panel B: Held-out flying sites & strata
    ax = axes[1]
    _clean_axes(ax)
    sites = [
        "Big Southern Butte (CFD, n=4)",
        "Valle de Bravo, MX (n=1,071)",
        "Tolmin–Kobala, SI (n=7)",
        "Owens Valley, US (n=8)",
        "Global random (n=1,730)",
        "Hard — top 3% relief (n=207)",
        "Bir Billing, IN (n=545)",
    ]
    u_best = [0.9, 4.9, 5.8, 6.4, 8.5, 9.5, 10.5]
    u_last = [0.6, 4.5, 5.1, 5.9, 8.4, 9.2, 10.4]
    ious_last = ["n/a", "0.821", "0.819", "0.714", "0.788", "0.798", "0.779"]

    ys = np.arange(len(sites))
    h = 0.36
    ax.barh(ys - h / 2, u_best, height=h, color=BLUE, alpha=0.88, edgecolor="white", label="b3_e300 (best.pt)", zorder=3)
    ax.barh(ys + h / 2, u_last, height=h, color=TEAL, alpha=0.92, edgecolor="white", label="b3_e300_last (last.pt)", zorder=3)

    for yi, ub, ul, iou_s in zip(ys, u_best, u_last, ious_last):
        badge = f"  {ul:.1f}%  (IoU {iou_s})" if iou_s != "n/a" else f"  {ul:.1f}%  (skill 0.970)"
        ax.text(max(ub, ul) + 0.15, yi + 0.04, badge, va="center", ha="left", fontsize=8.4, color="#1f2937", fontweight="bold")

    ax.set_yticks(ys)
    ax.set_yticklabels(sites, fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 15.6)
    ax.set_xlabel("10 m u / U_in RMSE (% — lower is better)")
    ax.set_title("B. Held-out flying sites & strata (never seen in training)", pad=10)
    ax.legend(loc="upper right", fontsize=8.4)

    fig.suptitle(
        "Worldwide b3 Surrogate: Accuracy Across Altitude and Unseen Flying Sites",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "b3_sites_and_heights.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        make_bsb_windninja_figure(),
        make_b3_scaling_figure(),
        make_b3_sites_and_heights_figure(),
    ]
    for p in paths:
        print(f"wrote {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
