"""步骤 7：生成 5 张出版级科研对比图（遵循 scientific-visualization 规范）。

设计原则：
    - Okabe-Ito 色盲友好色板 + 冗余线型/标记编码
    - 柱状图严格从 0 基线开始；误差棒明确标注为 95% Bootstrap CI（10,000 次重采样）
    - 清晰标注样本量 n、坐标轴单位、对数轴刻度、数据来源路径
    - 白底高对比、250 DPI、layout="constrained"、无裁剪遮挡
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

ROOT = Path(__file__).resolve().parent.parent
STUDY_DIR = ROOT / "results" / "study_v2"
FIG_DIR = STUDY_DIR / "figures"

# Okabe-Ito 色盲安全配色与冗余标记
COLORS = {
    "geoclip_raw_top1": "#94A3B8",
    "geoclip_cal": "#0072B2",
    "plonk_yfcc": "#009E73",
    "plonk_osv5m": "#E69F00",
    "streetclip": "#CC79A7",
    "streetclip_hier": "#8E44AD",
    "m4_local": "#56B4E9",
    "m4_crop_overpass": "#0284C7",
    "ensemble_local": "#D55E00",
    "gemini_zero": "#111827",
    "ensemble_routed_gemini": "#B91C1C",
    "geoclip_routed_gemini": "#374151",
    "deepseek_v41_flash_zero": "#6B7280",
}

LABELS = {
    "geoclip_raw_top1": "GeoCLIP (raw Top-1)",
    "geoclip_cal": "GeoCLIP (校准 25km)",
    "plonk_yfcc": "PLONK-YFCC (K=64)",
    "plonk_osv5m": "PLONK-OSV5M (K=64)",
    "streetclip": "StreetCLIP (645城)",
    "streetclip_hier": "StreetCLIP (层次)",
    "m4_local": "M4 Local (OCR+Photon)",
    "m4_crop_overpass": "M4+CropZoom+Overpass",
    "ensemble_local": "本地跨范式集成",
    "gemini_zero": "Gemini (零样本盲测)",
    "ensemble_routed_gemini": "集成路由+Gemini",
    "geoclip_routed_gemini": "GeoCLIP路由+Gemini",
}

MAIN_ORDER = [
    "geoclip_cal",
    "plonk_yfcc",
    "plonk_osv5m",
    "streetclip",
    "m4_local",
    "m4_crop_overpass",
    "ensemble_local",
]


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)


def fig1_overall_accuracy_ci(summary: dict):
    models = [m for m in MAIN_ORDER if m in summary["models"]]
    labels = [LABELS[m] for m in models]
    x = np.arange(len(models))
    w = 0.26

    a25 = [summary["models"][m]["overall"]["acc_25"] * 100 for m in models]
    a25_lo = [a25[i] - summary["models"][m]["overall"]["acc_25_ci95"][0] * 100 for i, m in enumerate(models)]
    a25_hi = [summary["models"][m]["overall"]["acc_25_ci95"][1] * 100 - a25[i] for i, m in enumerate(models)]

    a200 = [summary["models"][m]["overall"]["acc_200"] * 100 for m in models]
    a750 = [summary["models"][m]["overall"]["acc_750"] * 100 for m in models]

    med = [summary["models"][m]["overall"]["median_km"] for m in models]
    med_lo = [med[i] - summary["models"][m]["overall"]["median_ci95"][0] for i, m in enumerate(models)]
    med_hi = [summary["models"][m]["overall"]["median_ci95"][1] - med[i] for i, m in enumerate(models)]
    p90 = [summary["models"][m]["overall"]["p90_km"] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), layout="constrained")

    b1 = ax1.bar(x - w, a25, w, yerr=[a25_lo, a25_hi], capsize=3, error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"},
                 color="#0072B2", label="Acc@25km (含 95% CI)")
    b2 = ax1.bar(x, a200, w, color="#56B4E9", label="Acc@200km")
    b3 = ax1.bar(x + w, a750, w, color="#009E73", label="Acc@750km")
    for i, bar in enumerate(b1):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + a25_hi[i] + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, color="#003D66", fontweight="bold")
    for bars in (b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5, color="#1E293B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("命中率 (%)")
    ax1.set_title("(a) 分距离阈值命中率对比 (n=120)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.2)
    _style_ax(ax1)

    w2 = 0.36
    m1 = ax2.bar(x - w2 / 2, med, w2, yerr=[np.maximum(0, med_lo), np.maximum(0, med_hi)], capsize=3,
                 error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"}, color="#D55E00", label="中位误差 (含 95% CI)")
    m2 = ax2.bar(x + w2 / 2, p90, w2, color="#E69F00", alpha=0.88, label="P90 尾端误差")
    ax2.set_yscale("log")
    ax2.set_ylim(1, max(p90) * 3.5)
    for i, bar in enumerate(m1):
        h = bar.get_height()
        top_y = h + max(0.0, med_hi[i])
        ax2.text(bar.get_x() + bar.get_width() / 2, top_y * 1.16, f"{h:.0f}", ha="center", va="bottom", fontsize=7.4, color="#7C2D12", fontweight="bold")
    for bar in m2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h * 1.14, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, color="#78350F")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax2.set_ylabel("球面误差 (km，对数刻度，越低越好)")
    ax2.set_title("(b) 中位与 P90 误差分布 (n=120)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.2)
    _style_ax(ax2)

    fig.suptitle("7 大本地开源定位方案总体精度对比（dataset_v2, 3地域×4难度×10, 零 EXIF 盲测）", fontsize=12.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig1_overall_accuracy_ci.png", dpi=250)
    plt.close(fig)


def fig2_region_tier_heatmap(summary: dict):
    models = [m for m in ["geoclip_cal", "plonk_yfcc", "plonk_osv5m", "streetclip", "m4_crop_overpass", "ensemble_local"] if m in summary["models"]]
    regs = ["Global_Hot", "CN_Hot", "CN_NonHot"]
    reg_zh = {"Global_Hot": "Global_Hot\n(n=40)", "CN_Hot": "CN_Hot\n(n=40)", "CN_NonHot": "CN_NonHot\n(n=40)"}
    tiers = ["T1", "T2", "T3", "T4"]

    # 左：3地域 Acc@25km 矩阵；右：6个模型中“本地集成 / GeoCLIP / PLONK-YFCC”的 3×4 单元格 Acc@25km
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), layout="constrained")

    # Panel (a): 模型 x 地域 Acc@25km
    mat_reg = np.array([[summary["models"][m]["by_region"][r]["acc_25"] * 100 for r in regs] for m in models])
    im0 = axes[0].imshow(mat_reg, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    axes[0].set_xticks(np.arange(len(regs)))
    axes[0].set_xticklabels([reg_zh[r] for r in regs], fontsize=8.5)
    axes[0].set_yticks(np.arange(len(models)))
    axes[0].set_yticklabels([LABELS[m] for m in models], fontsize=8.5)
    for i in range(mat_reg.shape[0]):
        for j in range(mat_reg.shape[1]):
            v = mat_reg[i, j]
            axes[0].text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if v >= 55 else "#0F172A")
    axes[0].set_title("(a) 分地域 Acc@25km (%)", fontsize=10.5, fontweight="bold")
    fig.colorbar(im0, ax=axes[0], fraction=0.045, pad=0.03)

    # Panel (b): 模型 x 地域 中位误差 (km, log 色阶)
    mat_med = np.array([[max(0.5, summary["models"][m]["by_region"][r]["median_km"]) for r in regs] for m in models])
    im1 = axes[1].imshow(np.log10(mat_med), cmap="RdYlGn_r", vmin=0, vmax=3.3, aspect="auto")
    axes[1].set_xticks(np.arange(len(regs)))
    axes[1].set_xticklabels([reg_zh[r] for r in regs], fontsize=8.5)
    axes[1].set_yticks(np.arange(len(models)))
    axes[1].set_yticklabels(["" for _ in models])
    for i in range(mat_med.shape[0]):
        for j in range(mat_med.shape[1]):
            v = mat_med[i, j]
            txt = f"{v:.1f}" if v < 10 else f"{v:.0f}"
            lv = np.log10(v)
            axes[1].text(j, i, f"{txt}\nkm", ha="center", va="center", fontsize=8, fontweight="bold", color="white" if (lv > 2.3 or lv < 0.7) else "#0F172A")
    axes[1].set_title("(b) 分地域中位误差 (km, 越绿越准)", fontsize=10.5, fontweight="bold")
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.045, pad=0.03)
    cbar1.set_ticks([0, 1, 2, 3])
    cbar1.set_ticklabels(["1", "10", "100", "1000"])

    # Panel (c): 最佳本地集成的 3x4 难度热力图 (n=10/cell)
    best_key = "ensemble_local" if "ensemble_local" in summary["models"] else models[0]
    mat_cell = np.array([[summary["models"][best_key]["by_cell"][f"{r}__{t}"]["acc_25"] * 100 for t in tiers] for r in regs])
    im2 = axes[2].imshow(mat_cell, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    axes[2].set_xticks(np.arange(len(tiers)))
    axes[2].set_xticklabels(["T1\n地标", "T2\n街景", "T3\n郊区", "T4\n自然"], fontsize=8.5)
    axes[2].set_yticks(np.arange(len(regs)))
    axes[2].set_yticklabels(["Global_Hot", "CN_Hot", "CN_NonHot"], fontsize=8.5)
    for i in range(len(regs)):
        for j in range(len(tiers)):
            v = mat_cell[i, j]
            med_c = summary["models"][best_key]["by_cell"][f"{regs[i]}__{tiers[j]}"]["median_km"]
            axes[2].text(j, i, f"{v:.0f}%\n({med_c:.0f}km)", ha="center", va="center", fontsize=8, fontweight="bold", color="white" if v >= 55 else "#0F172A")
    axes[2].set_title(f"(c) {LABELS[best_key]} 3×4 明细\n(每格 n=10, 括号为中位误差)", fontsize=10.0, fontweight="bold")
    fig.colorbar(im2, ax=axes[2], fraction=0.045, pad=0.03)

    fig.suptitle("拆解“中国难题”：Global_Hot vs CN_Hot vs CN_NonHot 分层表现", fontsize=12.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig2_region_tier_heatmap.png", dpi=250)
    plt.close(fig)


def fig3_calibration_risk_coverage(summary: dict):
    sel = [m for m in ["geoclip_raw_top1", "geoclip_cal", "plonk_yfcc", "plonk_osv5m", "streetclip", "ensemble_local"] if m in summary["models"]]
    markers = ["s", "o", "^", "v", "D", "*"]
    lstyles = [":", "-", "--", "-.", ":", "-"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), layout="constrained")

    # (a) Reliability Diagram (5 bins)
    ax1.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.2, label="完美校准 (y=x)")
    for i, m in enumerate(sel):
        bins = [b for b in summary["models"][m]["calibration"]["bins_5"] if b["n"] > 0]
        xs = [b["avg_conf"] for b in bins]
        ys = [b["avg_acc"] for b in bins]
        ece = summary["models"][m]["calibration"]["ece_5bin"]
        ax1.plot(xs, ys, linestyle=lstyles[i], marker=markers[i], markersize=6.5, linewidth=1.8,
                 color=COLORS[m], label=f"{LABELS[m]} (ECE={ece:.3f})")
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel("模型置信度（5 桶均值）")
    ax1.set_ylabel("实际 Acc@25km 命中率")
    ax1.set_title("(a) 置信度可靠性图 (n=120，越贴虚线越诚实)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)
    _style_ax(ax1)

    # (b) Risk-Coverage Curve (accuracy vs coverage)
    for i, m in enumerate(sel):
        rc = summary["models"][m]["calibration"]["risk_coverage"]
        cov = [r["coverage"] * 100 for r in rc]
        acc = [r["acc_25"] * 100 for r in rc]
        auroc = summary["models"][m]["calibration"]["auroc_25"]
        ax2.plot(cov, acc, linestyle=lstyles[i], marker=markers[i], markersize=6.0, linewidth=1.8,
                 color=COLORS[m], label=f"{LABELS[m]} (AUROC={auroc:.3f})")
    ax2.set_xlim(8, 102)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("保留样本覆盖率 (%，按置信度从高到低排序)")
    ax2.set_ylabel("保留子集的 Acc@25km (%)")
    ax2.set_title("(b) 快路径门控曲线 (Risk-Coverage，越高越靠谱)", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True)
    _style_ax(ax2)

    fig.suptitle("置信度到底靠不靠谱？校准误差与自动化路由筛选能力对比", fontsize=12.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig3_calibration_risk_coverage.png", dpi=250)
    plt.close(fig)


def fig4_efficiency_and_vlm_pareto(summary: dict, vlm_summary: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), layout="constrained")

    # (a) Local Pareto: Acc@25 vs latency_ms (log scale), bubble = VRAM estimate
    vram_map = {}
    for key, fn in [("geoclip_cal", "geoclip_meta.json"), ("plonk_yfcc", "plonk_yfcc_meta.json"),
                    ("plonk_osv5m", "plonk_osv5m_meta.json"), ("streetclip", "streetclip_meta.json")]:
        p = STUDY_DIR / fn
        if p.exists():
            vram_map[key] = json.loads(p.read_text(encoding="utf-8")).get("peak_vram_mb", 1500)
    vram_map["m4_local"] = vram_map.get("geoclip_cal", 2600) + 250
    vram_map["m4_crop_overpass"] = vram_map.get("geoclip_cal", 2600) + 350
    vram_map["ensemble_local"] = vram_map.get("geoclip_cal", 2600) + vram_map.get("plonk_yfcc", 1300)

    offsets = {
        "geoclip_cal": (-2, 26),
        "plonk_yfcc": (-82, 24),
        "plonk_osv5m": (16, -8),
        "streetclip": (-10, -34),
        "m4_local": (-14, -30),
        "m4_crop_overpass": (0, 26),
        "ensemble_local": (16, 22),
    }
    for m in MAIN_ORDER:
        if m not in summary["models"]:
            continue
        lat_ms = max(1.0, summary["models"][m]["latency"]["median_ms"])
        a25 = summary["models"][m]["overall"]["acc_25"] * 100
        vr = vram_map.get(m, 1500)
        sz = max(70, vr / 6.5)
        ax1.scatter(lat_ms, a25, s=sz, color=COLORS[m], edgecolors="#0F172A", linewidth=1.0, alpha=0.88, zorder=4)
        dx, dy = offsets.get(m, (8, 6))
        ha = "center" if abs(dx) <= 10 else ("left" if dx > 0 else "right")
        ax1.annotate(
            f"{LABELS[m]}\n({lat_ms:.0f}ms, {a25:.1f}%)",
            (lat_ms, a25), textcoords="offset points", xytext=(dx, dy),
            ha=ha, va="center", fontsize=7.2, color="#0F172A",
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.8},
            bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": "#CBD5E1", "alpha": 0.92},
            zorder=5,
        )
    ax1.set_xscale("log")
    ax1.set_xlim(18, 22000)
    ax1.set_ylim(8, 56)
    ax1.set_xlabel("单图中位耗时 (ms，对数刻度，RTX 5060)")
    ax1.set_ylabel("Acc@25km (%)")
    ax1.set_title("(a) 本地开源方案精度–延迟–显存帕累托图 (n=120)\n(气泡面积 ≈ 峰值 VRAM)", fontsize=10.5, fontweight="bold")
    _style_ax(ax1)

    # (b) Aligned n=40 comparison: Local OSS vs Gemini VLM vs Routed
    order40 = [
        "streetclip", "plonk_osv5m", "geoclip_cal", "plonk_yfcc",
        "m4_local", "m4_crop_overpass", "ensemble_local",
        "gemini_zero", "geoclip_routed_gemini", "ensemble_routed_gemini",
    ]
    a40 = vlm_summary["aligned_n40"]
    keys40 = [k for k in order40 if k in a40]
    y = np.arange(len(keys40))
    vals25 = [a40[k]["acc_25"] for k in keys40]
    vals200 = [a40[k]["acc_200"] for k in keys40]
    h = 0.38
    b_a = ax2.barh(y - h / 2, vals25, h, color=[COLORS.get(k, "#64748B") for k in keys40], label="Acc@25km")
    b_b = ax2.barh(y + h / 2, vals200, h, color="#CBD5E1", edgecolor="#64748B", linewidth=0.6, label="Acc@200km")
    for bar in b_a:
        w = bar.get_width()
        ax2.text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax2.set_yticks(y)
    ax2.set_yticklabels([LABELS.get(k, k) for k in keys40], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("命中率 (%)")
    rs = vlm_summary["routing_savings_n40"]
    ax2.set_title(
        f"(b) 同集对齐横评：本地开源 vs 云端 VLM (n=40)\n"
        f"(集成路由省 {rs['ensemble_fastpath_pct']:.1f}% 调用 vs GeoCLIP 省 {rs['geoclip_fastpath_pct']:.1f}%)",
        fontsize=10.2, fontweight="bold",
    )
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)

    fig.suptitle("工程落地权衡：本地速度/显存开销与云端 VLM 精度–成本对比", fontsize=12.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig4_efficiency_and_vlm_pareto.png", dpi=250)
    plt.close(fig)


def fig5_robustness_and_attribution(summary: dict, rob: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), layout="constrained")

    # (a) Degradation robustness (n=48)
    modes = ["clean", "compressed", "blur"]
    x_labels = ["原图\n(Clean)", "社媒压缩\n(480px, Q=55)", "高斯模糊\n(r=3.0)"]
    x = np.arange(len(modes))
    rmodels = [("geoclip", "geoclip_cal", "o", "-"), ("plonk_yfcc", "plonk_yfcc", "^", "--"),
               ("plonk_osv5m", "plonk_osv5m", "v", "-."), ("streetclip", "streetclip", "D", ":")]
    for rk, ck, mk, ls in rmodels:
        if rk not in rob["models"]:
            continue
        ys = [rob["models"][rk][m]["acc_25"] for m in modes]
        ax1.plot(x, ys, marker=mk, linestyle=ls, linewidth=2.0, markersize=7, color=COLORS[ck], label=LABELS[ck])
        for xi, yi in zip(x, ys):
            dy = 7
            if xi == 0 and rk == "geoclip":
                dy = -13
            elif xi == 0 and rk == "streetclip":
                dy = 8
            ax1.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.4)
    all_rob_y = [rob["models"][rk][m]["acc_25"] for rk, _, _, _ in rmodels if rk in rob["models"] for m in modes]
    y_top = max(65.0, (max(all_rob_y) + 12.0) if all_rob_y else 65.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9.0)
    ax1.set_ylim(0, min(105.0, y_top))
    ax1.set_ylabel("Acc@25km (%)")
    ax1.set_title(f"(a) 画质退化鲁棒性消融 (分层抽样 n={rob['n']})", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)
    _style_ax(ax1)

    # (b) 3-Region GeoCLIP 100K Oracle Coverage vs Actual Hit@25km (GeoCLIP)
    regs = ["Global_Hot", "CN_Hot", "CN_NonHot"]
    x2 = np.arange(len(regs))
    cov_pct = [summary["oracle_coverage"][r]["covered_25km_pct"] for r in regs]
    hit_geo = [summary["models"]["geoclip_cal"]["by_region"][r]["acc_25"] * 100 for r in regs]
    hit_plk = [summary["models"]["plonk_yfcc"]["by_region"][r]["acc_25"] * 100 for r in regs]
    hit_ens = [summary["models"]["ensemble_local"]["by_region"][r]["acc_25"] * 100 for r in regs]

    w = 0.20
    b0 = ax2.bar(x2 - 1.5 * w, cov_pct, w, color="#94A3B8", edgecolor="#475569", linewidth=0.6, label="GeoCLIP 100K 库覆盖上限 (≤25km)")
    b1 = ax2.bar(x2 - 0.5 * w, hit_geo, w, color=COLORS["geoclip_cal"], label="GeoCLIP 实际 Acc@25")
    b2 = ax2.bar(x2 + 0.5 * w, hit_plk, w, color=COLORS["plonk_yfcc"], label="PLONK-YFCC 实际 Acc@25")
    b3 = ax2.bar(x2 + 1.5 * w, hit_ens, w, color=COLORS["ensemble_local"], label="本地集成 实际 Acc@25")
    for bars in (b0, b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Global_Hot\n(n=40)", "CN_Hot\n(n=40)", "CN_NonHot\n(n=40)"], fontsize=9.0)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("比例 / 命中率 (%)")
    ax2.set_title("(b) 候选库物理上限 vs 无库生成/集成突破", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)
    _style_ax(ax2)

    fig.suptitle("实战可靠性与根因归因：画质退化衰减与图库覆盖物理天花板", fontsize=12.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig5_robustness_and_attribution.png", dpi=250)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((STUDY_DIR / "summary_v2.json").read_text(encoding="utf-8"))
    rob = json.loads((STUDY_DIR / "robustness_v2.json").read_text(encoding="utf-8"))
    vlm_sum = json.loads((STUDY_DIR / "vlm_aligned_summary.json").read_text(encoding="utf-8"))

    fig1_overall_accuracy_ci(summary)
    fig2_region_tier_heatmap(summary)
    fig3_calibration_risk_coverage(summary)
    fig4_efficiency_and_vlm_pareto(summary, vlm_sum)
    fig5_robustness_and_attribution(summary, rob)
    print("Generated all 5 publication figures in", FIG_DIR)


if __name__ == "__main__":
    main()
