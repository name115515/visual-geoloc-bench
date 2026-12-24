import csv
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf_cache"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from geoclip import GeoCLIP
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RADII_KM = [1, 5, 10, 25, 50, 100, 200]


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_ece(confs: np.ndarray, hits: np.ndarray, n_bins: int = 5) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confs)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(hits[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def binary_nll(confs: np.ndarray, hits: np.ndarray) -> float:
    p = np.clip(confs, 1e-9, 1.0 - 1e-9)
    return float(-(hits * np.log(p) + (1.0 - hits) * np.log(1.0 - p)).mean())


def make_stratified_folds(hits: np.ndarray, n_splits: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    pos = np.where(hits == 1)[0].copy()
    neg = np.where(hits == 0)[0].copy()
    rng.shuffle(pos)
    rng.shuffle(neg)
    folds = [[] for _ in range(n_splits)]
    for i, idx in enumerate(pos):
        folds[i % n_splits].append(int(idx))
    for i, idx in enumerate(neg):
        folds[i % n_splits].append(int(idx))
    return [np.array(sorted(f), dtype=int) for f in folds]


@torch.no_grad()
def encode_locations_batched(model: GeoCLIP, gps_tensor: torch.Tensor, batch_size: int = 16384) -> torch.Tensor:
    chunks = []
    for i in range(0, len(gps_tensor), batch_size):
        feats = model.location_encoder(gps_tensor[i : i + batch_size])
        chunks.append(F.normalize(feats, dim=1))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def main():
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    model = GeoCLIP().to(device).eval()
    gallery_gps = model.gps_gallery
    gallery_feats = encode_locations_batched(model, gallery_gps)
    gallery_np = gallery_gps.cpu().numpy()
    gallery_lats, gallery_lons = gallery_np[:, 0], gallery_np[:, 1]
    logit_scale = model.logit_scale.exp().item()

    img_paths = sorted(Path("dataset/images").glob("*.jpg"))
    img_ids = [p.stem for p in img_paths]
    all_logits = []
    top1_lats, top1_lons = [], []
    masks_25km = []
    radius_probs_t1 = {r: [] for r in RADII_KM}

    for img_path in img_paths:
        with Image.open(img_path) as raw:
            x = model.image_encoder.preprocess_image(raw.convert("RGB")).to(device)
        img_feat = F.normalize(model.image_encoder(x), dim=1)
        logits = logit_scale * (img_feat @ gallery_feats.t())[0]
        probs_t1 = logits.softmax(dim=-1).cpu().numpy()

        top1_idx = int(torch.argmax(logits).item())
        t1_lat = float(gallery_lats[top1_idx])
        t1_lon = float(gallery_lons[top1_idx])
        dists = haversine_km(t1_lat, t1_lon, gallery_lats, gallery_lons)

        for r in RADII_KM:
            radius_probs_t1[r].append(float(probs_t1[dists <= float(r)].sum()))

        all_logits.append(logits.cpu())
        top1_lats.append(t1_lat)
        top1_lons.append(t1_lon)
        masks_25km.append(torch.from_numpy((dists <= 25.0).astype(np.float32)))

    logits_mat = torch.stack(all_logits, dim=0).to(device)
    mask25_mat = torch.stack(masks_25km, dim=0).to(device)

    truth = {}
    with open("dataset/manifest.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            truth[row["id"]] = row

    errs_km = np.array([
        float(haversine_km(float(truth[iid]["true_lat"]), float(truth[iid]["true_lon"]), plat, plon))
        for iid, plat, plon in zip(img_ids, top1_lats, top1_lons)
    ])
    hits_25 = (errs_km <= 25.0).astype(float)
    print(f"样本数: {len(hits_25)} | 命中 Acc@25km: {int(hits_25.sum())}/{len(hits_25)} ({hits_25.mean()*100:.1f}%)")

    print("\n=== Part A: 聚合半径敏感性 (T=1.0) ===")
    radius_results = []
    for r in RADII_KM:
        confs = np.array(radius_probs_t1[r], dtype=float)
        ece = compute_ece(confs, hits_25, n_bins=5)
        nll = binary_nll(confs, hits_25)
        hi_mask = confs >= 0.80
        hi_n = int(hi_mask.sum())
        hi_acc = float(hits_25[hi_mask].mean()) if hi_n > 0 else None
        radius_results.append({
            "radius_km": r,
            "mean_conf": round(float(confs.mean()), 4),
            "ece_5bin": round(ece, 4),
            "nll": round(nll, 4),
            "hi_conf_ge_80_n": hi_n,
            "hi_conf_ge_80_acc": round(hi_acc, 4) if hi_acc is not None else None,
        })
        hi_str = f"{hi_acc*100:5.1f}% ({int(hits_25[hi_mask].sum())}/{hi_n})" if hi_n > 0 else "N/A (0)"
        print(
            f"  r={r:3d} km | 平均置信度={confs.mean()*100:5.1f}% | "
            f"ECE={ece:.4f} | NLL={nll:.4f} | >=80%桶命中={hi_str}"
        )

    print("\n=== Part B: 5 折交叉验证温度缩放 ===")
    t_grid = np.logspace(-1.0, 1.0, 81)
    n_t = len(t_grid)
    top1_grid = np.zeros((n_t, len(img_ids)), dtype=np.float64)
    reg25_grid = np.zeros((n_t, len(img_ids)), dtype=np.float64)

    for ti, T in enumerate(t_grid):
        probs_t = torch.softmax(logits_mat / float(T), dim=-1)
        top1_grid[ti] = probs_t.max(dim=-1).values.cpu().numpy()
        reg25_grid[ti] = (probs_t * mask25_mat).sum(dim=-1).cpu().numpy()

    idx_t1 = int(np.argmin(np.abs(t_grid - 1.0)))
    raw_top1_p = top1_grid[idx_t1]
    raw_reg25_p = reg25_grid[idx_t1]

    folds = make_stratified_folds(hits_25, n_splits=5, seed=42)

    def run_cv(prob_grid: np.ndarray):
        oof_probs = np.zeros(len(img_ids), dtype=np.float64)
        chosen_ts = []
        for f_idx, val_idx in enumerate(folds):
            tr_idx = np.setdiff1d(np.arange(len(img_ids)), val_idx)
            best_ti = 0
            best_loss = float("inf")
            for ti in range(n_t):
                loss = binary_nll(prob_grid[ti, tr_idx], hits_25[tr_idx])
                if loss < best_loss:
                    best_loss = loss
                    best_ti = ti
            chosen_ts.append(float(t_grid[best_ti]))
            oof_probs[val_idx] = prob_grid[best_ti, val_idx]
        return oof_probs, chosen_ts

    oof_top1_ts, ts_top1 = run_cv(top1_grid)
    oof_reg25_ts, ts_reg25 = run_cv(reg25_grid)

    modes = [
        ("Raw Top-1 (T=1)", raw_top1_p, None),
        ("Top-1 + TS (CV)", oof_top1_ts, ts_top1),
        ("Region-25km (T=1)", raw_reg25_p, None),
        ("Region-25km + TS (CV)", oof_reg25_ts, ts_reg25),
    ]
    mode_results = []
    for name, p, ts in modes:
        ece = compute_ece(p, hits_25, n_bins=5)
        nll = binary_nll(p, hits_25)
        rec = {
            "mode": name,
            "mean_conf": round(float(p.mean()), 4),
            "ece_5bin": round(ece, 4),
            "nll": round(nll, 4),
        }
        if ts is not None:
            rec["T_folds"] = [round(x, 4) for x in ts]
            rec["T_mean"] = round(float(np.mean(ts)), 4)
            rec["T_median"] = round(float(np.median(ts)), 4)
            rec["hits_boundary"] = bool(any(x <= t_grid[0] + 1e-6 or x >= t_grid[-1] - 1e-6 for x in ts))
        mode_results.append(rec)
        extra = f" | T均值={np.mean(ts):.3f} (各折={[round(x,2) for x in ts]})" if ts else ""
        print(f"  {name:24s} | meanConf={p.mean()*100:5.1f}% | ECE={ece:.4f} | NLL={nll:.4f}{extra}")

    assert not any(np.isnan(r["ece_5bin"]) or np.isnan(r["nll"]) for r in mode_results)

    study = {
        "n_samples": len(img_ids),
        "acc_25km": round(float(hits_25.mean()), 4),
        "logit_scale": round(float(logit_scale), 4),
        "t_grid_range": [float(t_grid[0]), float(t_grid[-1])],
        "radius_sensitivity": radius_results,
        "temperature_scaling_cv5": mode_results,
    }
    json_path = out_dir / "calibration_study.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(study, f, ensure_ascii=False, indent=2)
    print(f"\n已保存数值结果: {json_path}")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7))

    rs = [d["radius_km"] for d in radius_results]
    eces = [d["ece_5bin"] for d in radius_results]
    axes[0].plot(rs, eces, "o-", linewidth=2.2, markersize=7, color="#4E79A7", label="区域聚合概率 ECE")
    axes[0].axhline(mode_results[0]["ece_5bin"], linestyle="--", color="#C84B31", linewidth=1.4, label=f"原始 Top-1 (ECE={mode_results[0]['ece_5bin']:.3f})")
    axes[0].set_xscale("log")
    axes[0].set_xticks(rs)
    axes[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].set_xlabel("区域聚合半径 r (km，对数刻度)")
    axes[0].set_ylabel("5 桶 ECE（越低越好）")
    axes[0].set_ylim(0, max(max(eces), mode_results[0]["ece_5bin"]) * 1.28)
    for r, e in zip(rs, eces):
        dy = 0.012 if r != 25 else -0.024
        axes[0].text(r, e + dy, f"{e:.3f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=7.8,
                     fontweight="bold" if r == 25 else "normal",
                     color="#1D3557" if r == 25 else "#333333")
    idx25 = rs.index(25)
    axes[0].scatter([25], [eces[idx25]], s=110, zorder=5, color="#4C9F70", edgecolor="white", linewidth=1.2)
    axes[0].set_title("聚合半径对 ECE 的影响 (T = 1)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper right")

    bar_labels = ["原始\nTop-1", "Top-1\n+温度缩放", "25km\n区域聚合", "25km聚合\n+温度缩放"]
    bar_vals = [m["ece_5bin"] for m in mode_results]
    bar_colors = ["#C84B31", "#F28E2B", "#4C9F70", "#4E79A7"]
    x = np.arange(len(bar_labels))
    bars = axes[1].bar(x, bar_vals, width=0.52, color=bar_colors)
    for b, v in zip(bars, bar_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bar_labels, fontsize=8.8)
    axes[1].set_ylabel("5 桶折外 ECE（越低越好）")
    axes[1].set_ylim(0, max(bar_vals) * 1.28)
    axes[1].set_title("校准方法对比（5 折分层 CV，n = 40）")
    axes[1].grid(axis="y", alpha=0.25)

    plt.suptitle("GeoCLIP 置信度校准实验（4D）：空间聚合半径与温度缩放对比", fontsize=12)
    plt.tight_layout()
    fig_path = out_dir / "calibration_radius_ts.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"已保存图表: {fig_path}")


if __name__ == "__main__":
    main()
