"""Render clean, airy speed and memory charts from recorded benchmark JSONs.

Run with:
    uv run --no-project --with matplotlib python benchmark/plot_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "charts"

COLORS = {
    "distmuon": "#94A3B8",     # soft slate gray
    "dion3": "#EA580C",        # warm orange
    "muon_full": "#2563EB",    # bright royal blue
    "muon_global": "#0D9488",  # vibrant teal
    "muon_local": "#059669",   # clean emerald
    "before": "#CBD5E1",       # light slate
    "after": "#0D9488",        # vibrant teal
    "text": "#0F172A",
    "muted": "#64748B",
    "grid": "#E2E8F0",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["text"],
            "text.color": COLORS["text"],
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.8,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.28,
        }
    )


def load_data() -> tuple[dict, dict, dict]:
    dion3 = json.loads((ROOT / "dion3_results.json").read_text())
    precision = json.loads((ROOT / "precision_results.json").read_text())
    workspace = json.loads((ROOT / "comm_results" / "workspace_sm120.json").read_text())
    return dion3, precision, workspace


def _find(rows: list[dict], case: str, variant: str) -> dict:
    for r in rows:
        if r["case"] == case and r["variant"] == variant:
            return r
    raise KeyError(f"Missing ({case!r}, {variant!r})")


def plot_pareto(dion3: dict, precision: dict) -> Path:
    """5-point Pareto chart: Speed vs Peak Scratch Memory (604M Dense FSDP)."""
    conf = dion3["runs"]["confirmation"]["results"]
    dual = precision["dual_compiled"]["results"]
    dm_tr = _find(dual, "dense", "distmuon_triton")

    # (title, detail, ms, mib, color, marker, size, dx, dy, ha, va, bold)
    points = [
        (
            "TorchTitan DistMuon",
            "100% rows",
            dm_tr["median_ms"],
            dm_tr["peak_step_extra_mib"],
            COLORS["distmuon"],
            "o",
            170,
            0.0,
            -68,
            "center",
            "top",
            False,
        ),
        (
            "Muonium Full",
            "100% rows · 1.38× faster",
            conf["muonium_restart"]["median_ms"],
            conf["muonium_restart"]["peak_step_extra_mib"],
            COLORS["muon_full"],
            "o",
            190,
            0.0,
            68,
            "center",
            "bottom",
            True,
        ),
        (
            "Microsoft Dion3",
            "25% global · Triton",
            conf["dion3_triton_post"]["median_ms"],
            conf["dion3_triton_post"]["peak_step_extra_mib"],
            COLORS["dion3"],
            "D",
            170,
            3.2,
            0,
            "left",
            "center",
            False,
        ),
        (
            "Muonium Global 25%",
            "NorMuon · matches Dion3",
            conf["muonium_normuon_25_global"]["median_ms"],
            conf["muonium_normuon_25_global"]["peak_step_extra_mib"],
            COLORS["muon_global"],
            "D",
            220,
            3.4,
            18,
            "left",
            "center",
            True,
        ),
        (
            "Muonium Local 25%",
            "0 collectives",
            conf["muonium_muon_25_restart"]["median_ms"],
            conf["muonium_muon_25_restart"]["peak_step_extra_mib"],
            COLORS["muon_local"],
            "s",
            190,
            3.4,
            -8,
            "left",
            "center",
            True,
        ),
    ]

    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    ax.grid(True, linestyle="--", alpha=0.65, zorder=0)
    ax.set_axisbelow(True)

    # Single clean comparison arrow: Dion3 -> Muonium Global 25%
    ax.annotate(
        "",
        xy=(
            conf["muonium_normuon_25_global"]["median_ms"] + 0.4,
            conf["muonium_normuon_25_global"]["peak_step_extra_mib"] + 48,
        ),
        xytext=(
            conf["dion3_triton_post"]["median_ms"] - 0.4,
            conf["dion3_triton_post"]["peak_step_extra_mib"] - 48,
        ),
        arrowprops={
            "arrowstyle": "->,head_width=0.38,head_length=0.45",
            "color": COLORS["muon_global"],
            "lw": 2.0,
            "ls": "--",
            "connectionstyle": "arc3,rad=0.14",
        },
        zorder=2,
    )
    ax.text(
        22.5,
        680,
        "20% faster & 4.0× less memory",
        fontsize=10.5,
        fontweight="bold",
        color=COLORS["muon_global"],
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#F0FDFA",
            "edgecolor": COLORS["muon_global"],
            "lw": 1.0,
        },
        zorder=4,
    )

    for title, detail, ms, mib, color, marker, size, dx, dy, ha, va, bold in points:
        ax.scatter(
            ms,
            mib,
            s=size,
            c=color,
            marker=marker,
            edgecolors="#FFFFFF",
            linewidths=1.8,
            zorder=4,
        )
        label = f"{title}\n{ms:.1f} ms · {mib:,.0f} MiB  ({detail})"
        ax.text(
            ms + dx,
            mib + dy,
            label,
            ha=ha,
            va=va,
            fontsize=9.8,
            fontweight="bold" if bold else "normal",
            color=COLORS["text"] if bold else COLORS["muted"],
            linespacing=1.35,
            zorder=5,
        )

    ax.text(
        83.5,
        1135,
        "↙ Better (faster & less memory)",
        fontsize=9.8,
        fontweight="bold",
        color=COLORS["muted"],
        ha="right",
        va="center",
    )

    ax.set_xlim(2, 86)
    ax.set_ylim(-20, 1210)
    ax.set_xlabel("Step Time (ms)  —  lower is faster", labelpad=10)
    ax.set_ylabel("Peak Scratch / Rank (MiB)  —  lower is better", labelpad=10)
    ax.set_title("Speed vs. Memory — 604M Dense FSDP", loc="center", pad=26, fontsize=15)
    ax.text(
        0.5,
        1.03,
        "2× RTX PRO 6000 Blackwell (SM120) · FP32 Shard(0) · 5 orthogonalization steps",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        color=COLORS["muted"],
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = OUT_DIR / "speed_memory_pareto.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_dense_bars(dion3: dict, precision: dict) -> Path:
    """Clean 5-bar vertical comparison: Speed (ms) and Peak Scratch (MiB)."""
    conf = dion3["runs"]["confirmation"]["results"]
    dual = precision["dual_compiled"]["results"]
    dm_tr = _find(dual, "dense", "distmuon_triton")

    # (label, ms, mib, color, bold)
    rows = [
        ("DistMuon\nFull", dm_tr["median_ms"], dm_tr["peak_step_extra_mib"], COLORS["distmuon"], False),
        ("Muonium\nFull", conf["muonium_restart"]["median_ms"], conf["muonium_restart"]["peak_step_extra_mib"], COLORS["muon_full"], True),
        ("MS Dion3\n25% Global", conf["dion3_triton_post"]["median_ms"], conf["dion3_triton_post"]["peak_step_extra_mib"], COLORS["dion3"], False),
        ("Muonium\n25% Global", conf["muonium_normuon_25_global"]["median_ms"], conf["muonium_normuon_25_global"]["peak_step_extra_mib"], COLORS["muon_global"], True),
        ("Muonium\n25% Local", conf["muonium_muon_25_restart"]["median_ms"], conf["muonium_muon_25_restart"]["peak_step_extra_mib"], COLORS["muon_local"], True),
    ]

    xs = [0.0, 1.15, 2.65, 3.80, 4.95]
    fig, (ax_ms, ax_mem) = plt.subplots(
        1, 2, figsize=(13.2, 4.7), gridspec_kw={"wspace": 0.22}
    )

    bar_w = 0.68
    for x, (label, ms, mib, color, bold) in zip(xs, rows, strict=True):
        ax_ms.bar(x, ms, width=bar_w, color=color, alpha=0.92, zorder=3)
        ax_ms.text(
            x,
            ms + 1.8,
            f"{ms:.1f} ms",
            va="bottom",
            ha="center",
            fontsize=10.2,
            fontweight="bold" if bold else "normal",
            color=COLORS["text"] if bold else COLORS["muted"],
        )

        ax_mem.bar(x, mib, width=bar_w, color=color, alpha=0.92, zorder=3)
        ax_mem.text(
            x,
            mib + 25,
            f"{mib:,.0f}",
            va="bottom",
            ha="center",
            fontsize=10.2,
            fontweight="bold" if bold else "normal",
            color=COLORS["text"] if bold else COLORS["muted"],
        )

    for ax in (ax_ms, ax_mem):
        ax.axvline(1.90, color="#CBD5E1", lw=1.0, ls=":", zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([r[0] for r in rows], fontsize=9.8)
        for tick, r in zip(ax.get_xticklabels(), rows, strict=True):
            if r[4]:
                tick.set_fontweight("bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(-0.6, 5.55)

    ax_ms.set_ylim(0, 90)
    ax_mem.set_ylim(0, 1240)
    ax_ms.set_ylabel("ms (lower is faster)", fontsize=10, fontweight="normal", color=COLORS["muted"])
    ax_mem.set_ylabel("MiB / rank (lower is better)", fontsize=10, fontweight="normal", color=COLORS["muted"])
    ax_ms.set_title("Step Time (ms) ↓", loc="center", pad=12, fontsize=12.5)
    ax_mem.set_title("Peak Scratch / Rank (MiB) ↓", loc="center", pad=12, fontsize=12.5)

    fig.suptitle("604M Dense FSDP — Speed & Memory", x=0.5, y=1.08, ha="center", fontsize=15, fontweight="bold")
    fig.text(
        0.5,
        1.005,
        "2× RTX PRO 6000 Blackwell (SM120) · FP32 Shard(0) · lower is better on both charts",
        ha="center",
        fontsize=10,
        color=COLORS["muted"],
    )

    out = OUT_DIR / "dense_speed_and_memory.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_experts(dion3: dict, workspace: dict) -> Path:
    """Clean 3-bar vertical chart for 268M Stacked MoE Experts."""
    exp = dion3["runs"]["experts"]["results"]
    dm_exp = _find(workspace["default"], "experts", "distmuon")

    rows = [
        ("TorchTitan\nDistMuon", dm_exp["median_ms"], dm_exp["peak_step_extra_mib"], COLORS["distmuon"], False),
        ("Muonium Full\n(100%)", exp["muonium_pe"]["median_ms"], exp["muonium_pe"]["peak_step_extra_mib"], COLORS["muon_full"], True),
        ("Muonium\nLocal 25%", exp["muonium_muon_25_restart"]["median_ms"], exp["muonium_muon_25_restart"]["peak_step_extra_mib"], COLORS["muon_local"], True),
    ]

    xs = [0.0, 1.0, 2.0]
    fig, (ax_ms, ax_mem) = plt.subplots(
        1, 2, figsize=(10.6, 4.3), gridspec_kw={"wspace": 0.24}
    )

    bar_w = 0.54
    for x, (label, ms, mib, color, bold) in zip(xs, rows, strict=True):
        ax_ms.bar(x, ms, width=bar_w, color=color, alpha=0.92, zorder=3)
        ms_lbl = f"{ms:.1f} ms\n(5.1× faster)" if label.endswith("25%") else f"{ms:.1f} ms"
        ax_ms.text(
            x,
            ms + 0.6,
            ms_lbl,
            va="bottom",
            ha="center",
            fontsize=10.3,
            fontweight="bold" if bold else "normal",
            color=COLORS["muon_local"] if label.endswith("25%") else (COLORS["text"] if bold else COLORS["muted"]),
        )

        ax_mem.bar(x, mib, width=bar_w, color=color, alpha=0.92, zorder=3)
        ax_mem.text(
            x,
            mib + 4,
            f"{mib:.0f} MiB",
            va="bottom",
            ha="center",
            fontsize=10.3,
            fontweight="bold" if bold else "normal",
            color=COLORS["text"] if bold else COLORS["muted"],
        )

    for ax in (ax_ms, ax_mem):
        ax.set_xticks(xs)
        ax.set_xticklabels([r[0] for r in rows], fontsize=10.5)
        for tick, r in zip(ax.get_xticklabels(), rows, strict=True):
            if r[4]:
                tick.set_fontweight("bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(-0.55, 2.55)

    ax_ms.set_ylim(0, 25.5)
    ax_mem.set_ylim(0, 175)
    ax_ms.set_ylabel("ms (lower is faster)", fontsize=10, fontweight="normal", color=COLORS["muted"])
    ax_mem.set_ylabel("MiB / rank (lower is better)", fontsize=10, fontweight="normal", color=COLORS["muted"])
    ax_ms.set_title("Step Time (ms) ↓", loc="center", pad=12, fontsize=12.5)
    ax_mem.set_title("Peak Scratch / Rank (MiB) ↓", loc="center", pad=12, fontsize=12.5)

    fig.suptitle("Stacked 3D MoE Experts (268M) — Speed & Memory", x=0.5, y=1.09, ha="center", fontsize=15, fontweight="bold")
    fig.text(
        0.5,
        1.01,
        "2× RTX PRO 6000 Blackwell (SM120) · 8 × (16, 2048, 1024) · Microsoft Dion3 does not support 3D experts",
        ha="center",
        fontsize=10,
        color=COLORS["muted"],
    )

    out = OUT_DIR / "experts_speed_and_memory.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_workspace(workspace: dict) -> Path:
    """Clean Before vs After chart for Workspace Auto-Chunking (Dense & Experts)."""
    ws = workspace["pre_post"]
    d_b, d_a = _find(ws, "dense", "base"), _find(ws, "dense", "final")
    e_b, e_a = _find(ws, "experts", "base"), _find(ws, "experts", "final")

    labels = ["604M Dense", "268M Experts"]
    before_ms = [d_b["median_ms"], e_b["median_ms"]]
    after_ms = [d_a["median_ms"], e_a["median_ms"]]
    before_mem = [d_b["peak_step_extra_mib"], e_b["peak_step_extra_mib"]]
    after_mem = [d_a["peak_step_extra_mib"], e_a["peak_step_extra_mib"]]

    fig, (ax_ms, ax_mem) = plt.subplots(
        1, 2, figsize=(10.6, 4.0), gridspec_kw={"wspace": 0.24}
    )

    xs = [0.0, 1.25]
    w = 0.36
    gap = 0.05

    # Speed panel
    b1 = ax_ms.bar([x - w / 2 - gap for x in xs], before_ms, width=w, color=COLORS["before"], label="Before (unbounded)", zorder=3)
    b2 = ax_ms.bar([x + w / 2 + gap for x in xs], after_ms, width=w, color=COLORS["after"], label="After (auto-chunking)", zorder=3)
    for r1, r2, v1, v2 in zip(b1, b2, before_ms, after_ms, strict=True):
        ax_ms.text(r1.get_x() + r1.get_width() / 2, v1 + 1.8, f"{v1:.1f} ms", ha="center", va="bottom", fontsize=10, color=COLORS["muted"])
        pct = (1 - v2 / v1) * 100
        ax_ms.text(r2.get_x() + r2.get_width() / 2, v2 + 1.8, f"{v2:.1f} ms\n(−{pct:.0f}%)", ha="center", va="bottom", fontsize=10, fontweight="bold", color=COLORS["muon_local"])
    ax_ms.set_ylim(0, 88)
    ax_ms.set_title("Step Time (ms) ↓", loc="center", pad=12, fontsize=12.5)
    ax_ms.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5)

    # Memory panel
    m1 = ax_mem.bar([x - w / 2 - gap for x in xs], before_mem, width=w, color=COLORS["before"], zorder=3)
    m2 = ax_mem.bar([x + w / 2 + gap for x in xs], after_mem, width=w, color=COLORS["after"], zorder=3)
    for r1, r2, v1, v2 in zip(m1, m2, before_mem, after_mem, strict=True):
        ax_mem.text(r1.get_x() + r1.get_width() / 2, v1 + 30, f"{v1:,.0f} MiB", ha="center", va="bottom", fontsize=10, color=COLORS["muted"])
        red = v1 / v2
        ax_mem.text(r2.get_x() + r2.get_width() / 2, v2 + 30, f"{v2:,.0f} MiB\n({red:.1f}× less)", ha="center", va="bottom", fontsize=10, fontweight="bold", color=COLORS["muon_local"])
    ax_mem.set_ylim(0, 1480)
    ax_mem.set_title("Peak Scratch / Rank (MiB) ↓", loc="center", pad=12, fontsize=12.5)

    for ax in (ax_ms, ax_mem):
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Workspace Auto-Chunking — Faster & 3–8× Less Memory", x=0.5, y=1.11, ha="center", fontsize=15, fontweight="bold")
    fig.text(
        0.5,
        1.02,
        "2× RTX PRO 6000 Blackwell (SM120) · Muonium full-matrix Newton-Schulz before vs. after auto-chunking",
        ha="center",
        fontsize=10,
        color=COLORS["muted"],
    )

    out = OUT_DIR / "workspace_memory_savings.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dion3, precision, workspace = load_data()
    paths = [
        plot_pareto(dion3, precision),
        plot_dense_bars(dion3, precision),
        plot_experts(dion3, workspace),
        plot_workspace(workspace),
    ]
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
