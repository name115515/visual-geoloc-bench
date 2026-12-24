import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geoclip
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

GALLERY_CSV = Path(geoclip.__file__).resolve().parent / "model" / "gps_gallery" / "coordinates_100K.csv"


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_ece(confs: np.ndarray, hits: np.ndarray, n_bins: int = 5):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confs)
    ece = 0.0
    bins_info = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_info.append((0.5 * (lo + hi), np.nan, np.nan, 0))
            continue
        avg_conf = float(confs[mask].mean())
        avg_acc = float(hits[mask].mean())
        ece += (cnt / n) * abs(avg_acc - avg_conf)
        bins_info.append((0.5 * (lo + hi), avg_conf, avg_acc, cnt))
    return ece, bins_info


def main():
    if len(sys.argv) < 2:
        print("用法: python evaluate.py results/geoclip_raw.jsonl")
        sys.exit(1)

    pred_path = Path(sys.argv[1])
    manifest_path = Path("dataset/manifest.csv")
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    truth = {}
    with open(manifest_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            truth[row["id"]] = row

    preds = []
    with open(pred_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                preds.append(json.loads(line))

    gallery = pd.read_csv(GALLERY_CSV)
    g_lats = gallery["LAT"].to_numpy()
    g_lons = gallery["LON"].to_numpy()

    rows = []
    for p in preds:
        t = truth[p["id"]]
        tlat, tlon = float(t["true_lat"]), float(t["true_lon"])
        plat, plon = float(p["top1_lat"]), float(p["top1_lon"])

        err_km = float(haversine_km(tlat, tlon, plat, plon))
        top10_errs = [float(haversine_km(tlat, tlon, c["lat"], c["lon"])) for c in p["top10"]]
        top10_min_km = min(top10_errs)

        g_dists = haversine_km(tlat, tlon, g_lats, g_lons)
        oracle_min_km = float(g_dists.min())
        true_density_25km = int((g_dists <= 25.0).sum())

        hit_25 = int(err_km <= 25.0)
        if hit_25:
            outcome = "Hit@25km"
        elif oracle_min_km > 25.0:
            outcome = "Gallery_Miss"
        else:
            outcome = "Vision_Miss"

        rows.append({
            "id": p["id"],
            "region": t["region"],
            "tier": t["tier"],
            "place_zh": t["place_zh"],
            "err_km": round(err_km, 2),
            "top10_min_km": round(top10_min_km, 2),
            "oracle_min_km": round(oracle_min_km, 2),
            "true_density_25km": true_density_25km,
            "pred_density_1km": p["pred_density_1km"],
            "pred_density_25km": p["pred_density_25km"],
            "top1_prob": p["top1_prob"],
            "region_prob_25km": p["region_prob_25km"],
            "hit_25": hit_25,
            "hit_200": int(err_km <= 200.0),
            "hit_750": int(err_km <= 750.0),
            "recall10_25": int(top10_min_km <= 25.0),
            "outcome": outcome,
        })

    df = pd.DataFrame(rows)
    stem = pred_path.stem.replace("_raw", "")
    eval_csv = out_dir / f"{stem}_eval.csv"
    df.to_csv(eval_csv, index=False, encoding="utf-8-sig")

    def summarize(sub: pd.DataFrame, name: str):
        med = sub["err_km"].median()
        p90 = sub["err_km"].quantile(0.90)
        a25 = sub["hit_25"].mean() * 100
        a200 = sub["hit_200"].mean() * 100
        a750 = sub["hit_750"].mean() * 100
        r10 = sub["recall10_25"].mean() * 100
        ora_med = sub["oracle_min_km"].median()
        gmiss = int((sub["outcome"] == "Gallery_Miss").sum())
        vmiss = int((sub["outcome"] == "Vision_Miss").sum())
        print(
            f"{name:12s} (n={len(sub):2d}) | 中位误差={med:6.1f}km | P90={p90:7.1f}km | "
            f"Acc@25/200/750={a25:5.1f}/{a200:5.1f}/{a750:5.1f}% | Top10@25={r10:5.1f}% | "
            f"Oracle中位={ora_med:4.1f}km | 失误(库缺失={gmiss}, 视觉错={vmiss})"
        )

    print("\n================ 1. 总体与分地域误差（猜想 B） ================")
    summarize(df, "ALL")
    for reg in ["Global_Hot", "CN_NonHot"]:
        summarize(df[df["region"] == reg], reg)

    print("\n================ 2. 分难度档位中位误差 / Acc@25km ================")
    for reg in ["Global_Hot", "CN_NonHot"]:
        for tier in ["T1", "T2", "T3", "T4"]:
            sub = df[(df["region"] == reg) & (df["tier"] == tier)]
            print(
                f"  {reg:10s} x {tier} | 中位误差={sub['err_km'].median():6.1f}km | "
                f"Acc@25={sub['hit_25'].mean()*100:5.1f}% | "
                f"库缺失={(sub['outcome']=='Gallery_Miss').sum()}/5 | "
                f"视觉错={(sub['outcome']=='Vision_Miss').sum()}/5"
            )

    hits = df["hit_25"].to_numpy(dtype=float)
    raw_conf = df["top1_prob"].to_numpy(dtype=float)
    reg_conf = df["region_prob_25km"].to_numpy(dtype=float)

    ece_raw, bins_raw = compute_ece(raw_conf, hits, n_bins=5)
    ece_reg, bins_reg = compute_ece(reg_conf, hits, n_bins=5)

    print("\n================ 3. 置信度校准对比 @25km（猜想 A） ================")
    print(f"实际总命中率 Acc@25km: {hits.mean()*100:.1f}%")
    print(f"原始 Top-1 概率  | 平均置信度={raw_conf.mean()*100:5.2f}% | ECE={ece_raw:.4f}")
    print(f"25km 区域聚合概率 | 平均置信度={reg_conf.mean()*100:5.2f}% | ECE={ece_reg:.4f}")
    print("  [25km 区域概率分桶详情]:")
    for center, c, a, cnt in bins_reg:
        if cnt > 0:
            print(f"    桶中心 {center:.1f} | 样本={cnt:2d} | 平均置信度={c*100:5.1f}% | 实际命中率={a*100:5.1f}%")

    print("\n================ 4. 翻车最离谱的 Top-5 ================")
    worst = df.sort_values("err_km", ascending=False).head(5)
    for _, r in worst.iterrows():
        print(
            f"  {r['id']} | {r['region']:10s} {r['tier']} | {r['place_zh']} | "
            f"误差={r['err_km']:7.1f}km | Oracle={r['oracle_min_km']:5.1f}km ({r['outcome']}) | "
            f"top1_p={r['top1_prob']*100:4.2f}% | reg25_p={r['region_prob_25km']*100:5.1f}%"
        )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for ax, title, bins_info, ece in [
        (axes[0], f"原始 Top-1 概率\nECE = {ece_raw:.3f}", bins_raw, ece_raw),
        (axes[1], f"25km 区域聚合概率\nECE = {ece_reg:.3f}", bins_reg, ece_reg),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="gray", label="完美校准 (y=x)")
        xs = [b[1] for b in bins_info if b[3] > 0]
        ys = [b[2] for b in bins_info if b[3] > 0]
        ns = [b[3] for b in bins_info if b[3] > 0]
        ax.plot(xs, ys, "o-", linewidth=2, markersize=8, label="实际表现")
        for x, y, n in zip(xs, ys, ns):
            ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("模型置信度（分桶均值）")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("实际 Acc@25km 命中率")
    plt.suptitle("GeoCLIP 置信度可靠性图（越贴近虚线越靠谱）", fontsize=12)
    plt.tight_layout()
    fig1 = out_dir / f"{stem}_reliability.png"
    plt.savefig(fig1, dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = ["Global_Hot\n(n=20)", "CN_NonHot\n(n=20)"]
    regs = ["Global_Hot", "CN_NonHot"]
    hit_cnt = [int(((df["region"] == r) & (df["outcome"] == "Hit@25km")).sum()) for r in regs]
    vis_cnt = [int(((df["region"] == r) & (df["outcome"] == "Vision_Miss")).sum()) for r in regs]
    gal_cnt = [int(((df["region"] == r) & (df["outcome"] == "Gallery_Miss")).sum()) for r in regs]

    x = np.arange(len(regs))
    ax.bar(x, hit_cnt, width=0.5, label="命中 Acc@25km", color="#4C9F70")
    ax.bar(x, vis_cnt, bottom=hit_cnt, width=0.5, label="视觉错 (库里有但没认出)", color="#E09F3E")
    ax.bar(
        x, gal_cnt, bottom=np.array(hit_cnt) + np.array(vis_cnt),
        width=0.5, label="库缺失 (25km内无候选点)", color="#C84B31"
    )
    for i in range(len(regs)):
        if hit_cnt[i] > 0:
            ax.text(i, hit_cnt[i] / 2, str(hit_cnt[i]), ha="center", va="center", color="white", fontweight="bold")
        if vis_cnt[i] > 0:
            ax.text(i, hit_cnt[i] + vis_cnt[i] / 2, str(vis_cnt[i]), ha="center", va="center", color="white", fontweight="bold")
        if gal_cnt[i] > 0:
            ax.text(i, hit_cnt[i] + vis_cnt[i] + gal_cnt[i] / 2, str(gal_cnt[i]), ha="center", va="center", color="white", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("样本数量（张）")
    ax.set_title("GeoCLIP 定位结果与失败归因（Global_Hot vs CN_NonHot）")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_ylim(0, 24)
    plt.tight_layout()
    fig2 = out_dir / f"{stem}_attribution.png"
    plt.savefig(fig2, dpi=150)
    plt.close()

    print(f"\n已保存明细表: {eval_csv}")
    print(f"已保存图表:   {fig1}, {fig2}")


if __name__ == "__main__":
    main()
