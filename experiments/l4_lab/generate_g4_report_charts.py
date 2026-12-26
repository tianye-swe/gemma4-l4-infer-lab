#!/usr/bin/env python3
"""Generate publication-quality charts from Gemma 4 E4B Lecture 10 experiment JSONs."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "/content/results"
OUT_DIR = "/content/report_charts_g4"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(name: str):
    with open(os.path.join(RESULTS_DIR, name)) as f:
        return json.load(f)


def make_chart1_vram():
    configs = [
        ("BF16 Baseline\n(MM ON)", 15.32, 38717, 30973),
        ("Step 1\nBF16 lm-only", 14.41, 51299, 41039),
        ("Step 2A\nFP8 Weight", 10.79, 96403, 77122),
        ("FP8 + MTP\n(s=3, d=4)", 10.93, 79545, 63636),
        ("Step 2B (Patched)\nFP8 W + FP8 KV", 10.79, 192807, 154245),
    ]
    labels = [c[0] for c in configs]
    weights = [c[1] for c in configs]
    full_tok = [c[2] / 1000.0 for c in configs]
    swa_tok = [c[3] / 1000.0 for c in configs]

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    bars = ax1.bar(x, weights, width=0.58, color=["#64748b", "#3b82f6", "#10b981", "#8b5cf6", "#059669"], edgecolor="#1f2937", linewidth=0.7)
    ax1.axhline(23.0, color="#ef4444", linestyle=":", linewidth=1.2, label="NVIDIA L4 VRAM (23 GB)")
    ax1.set_title("Model Weight Memory Usage (GB)")
    ax1.set_ylabel("Weight VRAM (GB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 25)
    ax1.legend(loc="upper right", fontsize=8.5)
    for b, w in zip(bars, weights):
        ax1.text(b.get_x() + b.get_width() / 2, w + 0.4, f"{w:.2f} GB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    w_bar = 0.36
    b1 = ax2.bar(x - w_bar / 2, full_tok, width=w_bar, color="#2563eb", label="Full KV Pool (K tokens)", edgecolor="#1f2937", linewidth=0.6)
    b2 = ax2.bar(x + w_bar / 2, swa_tok, width=w_bar, color="#f59e0b", label="SWA KV Pool (K tokens)", edgecolor="#1f2937", linewidth=0.6)
    ax2.set_title("KV Cache Capacity (5.0x Expansion)")
    ax2.set_ylabel("Allocated Tokens (K)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 230)
    ax2.legend(loc="upper left", fontsize=8.8)
    for b, val in zip(b1, full_tok):
        ax2.text(b.get_x() + b.get_width() / 2, val + 3, f"{val:.1f}K", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b, val in zip(b2, swa_tok):
        ax2.text(b.get_x() + b.get_width() / 2, val + 3, f"{val:.1f}K", ha="center", va="bottom", fontsize=7.6)

    fig.suptitle("Gemma 4 E4B on NVIDIA L4 (23 GB) — Memory Ledger & KV Pool Capacity", fontsize=13.5, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "01_g4_vram_ledger.png"))
    plt.close(fig)


def make_chart2_roofline():
    series = [
        ("BF16 Baseline (MM ON)", "l4_gemma4_e4b_bf16_roofline.json", "#64748b", "--", "o"),
        ("Step 1: BF16 lm-only", "g4_bf16_lmonly_roofline.json", "#3b82f6", "-", "s"),
        ("Step 2A: FP8 Weight", "g4_fp8_w_roofline.json", "#10b981", "-", "^"),
        ("Step 2B: FP8 W+KV (Patched)", "g4_fp8_wkv_patched_roofline.json", "#047857", "-.", "D"),
        ("Step 3B: BF16 MTP s=3", "g4_mtp_s3_roofline.json", "#f59e0b", "-", "v"),
        ("Combo: FP8 + MTP s=3", "g4_fp8_mtp_s3_roofline.json", "#8b5cf6", "-", "*"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))
    for label, fname, color, ls, mk in series:
        d = load_json(fname)["rows"]
        concs = [r["conc"] for r in d]
        tpots = [r["tpot_p50_ms"] for r in d]
        pk_tps = [r["pk_gen_tps"] for r in d]
        ms = 9 if mk == "*" else 6
        ax1.plot(concs, tpots, linestyle=ls, marker=mk, markersize=ms, linewidth=2.0, color=color, label=label)
        ax2.plot(concs, pk_tps, linestyle=ls, marker=mk, markersize=ms, linewidth=2.0, color=color, label=label)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax1.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax1.set_xlabel("Concurrency")
    ax1.set_ylabel("TPOT P50 (ms) — lower is faster")
    ax1.set_title("Decode Latency (TPOT P50) & Crossover Point")
    ax1.annotate("FP8+MTP wins\n(16.25ms, 2.43x)", xy=(1, 16.25), xytext=(1.6, 12.2),
                 arrowprops=dict(arrowstyle="->", color="#8b5cf6", lw=1.2), fontsize=8.3, color="#6d28d9", fontweight="bold")
    ax1.annotate("Crossover:\npure FP8 beats\nFP8+MTP", xy=(16, 27.18), xytext=(11, 15.0),
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2), fontsize=8.2, color="#065f46", fontweight="bold")
    ax1.set_ylim(10, 52)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax2.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax2.set_xlabel("Concurrency")
    ax2.set_ylabel("Peak Generation Throughput (tok/s)")
    ax2.set_title("Peak Generation Throughput (pkGenTPS)")
    ax2.annotate("1,932 tok/s\n(pkKV = 6.0%)", xy=(64, 1932.2), xytext=(22, 1740),
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2), fontsize=8.5, color="#065f46", fontweight="bold")
    ax2.set_ylim(0, 2150)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("Gemma 4 E4B Roofline Sweep — Latency vs Throughput (NVIDIA L4, 23 GB)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "02_g4_roofline_tpot_tps.png"))
    plt.close(fig)


def make_chart3_mtp():
    steps = ["No MTP\n(Step 1)", "MTP s=1\n(d=2)", "MTP s=3\n(d=4)", "MTP s=5\n(d=6)"]
    verify_cg = [0.0, 0.18, 0.59, 1.07]
    accept_rate = [0.0, 64.4, 39.0, 27.1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    for label, fname, color, mk in [
        ("No MTP (BF16 lm-only)", "g4_bf16_lmonly_roofline.json", "#64748b", "o"),
        ("MTP s=1 (d=2)", "g4_mtp_s1_roofline.json", "#3b82f6", "s"),
        ("MTP s=3 (d=4) [sweet spot]", "g4_mtp_s3_roofline.json", "#10b981", "^"),
        ("MTP s=5 (d=6)", "g4_mtp_s5_roofline.json", "#ef4444", "D"),
    ]:
        rows = [r for r in load_json(fname)["rows"] if r["conc"] <= 16]
        ax1.plot([r["conc"] for r in rows], [r["tpot_p50_ms"] for r in rows], marker=mk, linewidth=2.1, color=color, label=label)
    ax1.set_xticks([1, 4, 8, 16])
    ax1.set_xlabel("Concurrency")
    ax1.set_ylabel("TPOT P50 (ms)")
    ax1.set_title("MTP Hyperparameter Sweep (BF16 lm-only)")
    ax1.set_ylim(20, 48)
    ax1.legend(loc="upper left", fontsize=8.4)
    ax1.annotate("s=1 slower than\nno-MTP at conc=16", xy=(16, 44.45), xytext=(8.2, 44.8),
                 arrowprops=dict(arrowstyle="->", color="#3b82f6", lw=1.1), fontsize=8.0, color="#1d4ed8")

    x = np.arange(3)
    ax2_r = ax2.twinx()
    b_cg = ax2.bar(x - 0.19, verify_cg[1:], width=0.35, color="#8b5cf6", label="Verify CUDA Graph (GB)", edgecolor="#1f2937", linewidth=0.6)
    b_ar = ax2_r.bar(x + 0.19, accept_rate[1:], width=0.35, color="#f59e0b", label="Accept Rate (%)", edgecolor="#1f2937", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(steps[1:])
    ax2.set_ylabel("Verify CG VRAM (GB)", color="#6d28d9")
    ax2_r.set_ylabel("Accept Rate (%)", color="#b45309")
    ax2.set_ylim(0, 1.35)
    ax2_r.set_ylim(0, 82)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("Verify CG Overhead vs Token Accept Rate")
    for b, v in zip(b_cg, verify_cg[1:]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f} GB", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for b, v in zip(b_ar, accept_rate[1:]):
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper center", fontsize=8.0)

    fig.suptitle("Step 3: Speculative Decoding (FROZEN_KV_MTP) Sweep & VRAM Trade-off", fontsize=13.5, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "03_g4_mtp_ablation.png"))
    plt.close(fig)


def make_chart4_chunk_and_lcb():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))

    chunks = ["512\n(mixed OFF)", "2048\n(mixed OFF)", "4096\n(default)", "512\n(+mixed ON)"]
    itl_max = [
        load_json("g4_chunk_512_mixed.json")["summary"]["short_itl_max_ms"],
        load_json("g4_chunk_2048_mixed.json")["summary"]["short_itl_max_ms"],
        load_json("g4_chunk_4096_mixed.json")["summary"]["short_itl_max_ms"],
        load_json("g4_chunk_512_mixed_mixed.json")["summary"]["short_itl_max_ms"],
    ]
    x = np.arange(len(chunks))
    colors = ["#ef4444", "#f97316", "#f59e0b", "#10b981"]
    bars = ax1.bar(x, itl_max, width=0.56, color=colors, edgecolor="#1f2937", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(chunks, fontsize=8.8)
    ax1.set_ylabel("Short-Request ITL MAX (ms) — lower is better")
    ax1.set_title("Step 4: Head-of-Line Blocking (chunk=8192 OOM)")
    ax1.set_ylim(0, 7700)
    for b, v in zip(bars, itl_max):
        ax1.text(b.get_x() + b.get_width() / 2, v + 140, f"{v:,.0f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.annotate("45.9x lower!\n(Long TTFT +2.1%)", xy=(3, 143.4), xytext=(1.9, 2600),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4), fontsize=8.7, color="#065f46", fontweight="bold", ha="center")

    lcb_labels = ["BF16 Baseline\n(mm ON)", "Step 2A:\nFP8 Weight", "Step 2B (Patched):\nFP8 W + FP8 KV"]
    pass_rates = [
        load_json("l4_lcb_lite_comparison.json")["gemma4_e4b_mtp"]["pass_rate_pct"],
        load_json("lcb_g4_fp8_w.json")["pass_rate_pct"],
        load_json("lcb_g4_fp8_wkv_patched.json")["pass_rate_pct"],
    ]
    counts = ["14/15", "15/15", "14/15"]
    x2 = np.arange(len(lcb_labels))
    bars2 = ax2.bar(x2, pass_rates, width=0.52, color=["#64748b", "#10b981", "#047857"], edgecolor="#1f2937", linewidth=0.7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lcb_labels, fontsize=9.0)
    ax2.set_ylabel("LiveCodeBench Lite Pass@1 (%)")
    ax2.set_title("Quantization Quality Check (15 Easy Stdin Problems)")
    ax2.set_ylim(0, 118)
    for b, pct, cnt in zip(bars2, pass_rates, counts):
        ax2.text(b.get_x() + b.get_width() / 2, pct + 2.2, f"{pct:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    fig.suptitle("Step 4 Mixed Prefill/Decode Tail Latency & Quantization Pass@1 Accuracy", fontsize=13.5, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "04_g4_chunked_prefill_and_lcb.png"))
    plt.close(fig)


if __name__ == "__main__":
    make_chart1_vram()
    make_chart2_roofline()
    make_chart3_mtp()
    make_chart4_chunk_and_lcb()
    print("Generated 4 charts in", OUT_DIR)
    for fn in sorted(os.listdir(OUT_DIR)):
        sz = os.path.getsize(os.path.join(OUT_DIR, fn)) // 1024
        print(f"  {fn}: {sz} KB")
