"""步骤 3：统一多范式评测与统计显著性引擎（n=120）。

标准输入 JSONL 每行字段：
    {
        "id": "v2_001",
        "top1_lat": 51.5007,
        "top1_lon": -0.1246,
        "confidence": 0.92,          # 主校准置信度 P(err <= 25km)
        "confidence_raw": 0.012,     # 可选：未校准原始置信度
        "topk": [{"lat": ..., "lon": ..., "prob": ...}, ...],
        "latency_ms": 14.2,
        "source": "...",             # 可选：路由/方法来源标签
        "meta": {...}
    }

统计功能：
    - Median / Mean / P90 球面距离（Haversine km）
    - Acc@1 / 25 / 200 / 750 / 2500 km, Top5@25km, Top10@25km
    - 10,000 次 Bootstrap 95% 置信区间（seed=2026）
    - McNemar 精确检验（配对 Acc@25 / Acc@200 差异）与 Wilcoxon 符号秩检验（配对误差差异）
    - ECE（5 桶与 10 桶）、Brier Score、NLL、AUROC、Spearman ρ(conf, -err)
    - Risk-Coverage 曲线（覆盖率 10%..100% 时高置信子集 Acc@25km）
    - 3 地域 × 4 难度完整拆解与 GeoCLIP 100K Oracle 库覆盖归因
"""
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_V2 = ROOT / "dataset_v2" / "manifest_v2.csv"


def _resolve_gallery_csv() -> Path:
    try:
        import geoclip

        pkg_csv = Path(geoclip.__file__).resolve().parent / "model" / "gps_gallery" / "coordinates_100K.csv"
        if pkg_csv.exists():
            return pkg_csv
    except Exception:
        pass
    return ROOT / ".venv/Lib/site-packages/geoclip/model/gps_gallery/coordinates_100K.csv"


GALLERY_CSV = _resolve_gallery_csv()


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    dist = 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return float(dist) if np.ndim(dist) == 0 else dist


def bootstrap_ci(values: np.ndarray, stat_fn, n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    vals = np.asarray(values, dtype=float)
    point = float(stat_fn(vals))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    stats = stat_fn(vals[idx])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def compute_ece(confs: np.ndarray, hits: np.ndarray, n_bins: int = 5) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confs)
    ece = 0.0
    bins_info = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_info.append({"center": round(0.5 * (lo + hi), 3), "avg_conf": None, "avg_acc": None, "n": 0})
            continue
        avg_conf = float(confs[mask].mean())
        avg_acc = float(hits[mask].mean())
        ece += (cnt / n) * abs(avg_acc - avg_conf)
        bins_info.append({"center": round(0.5 * (lo + hi), 3), "avg_conf": round(avg_conf, 4), "avg_acc": round(avg_acc, 4), "n": cnt})
    return float(ece), bins_info


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """无依赖精确 AUROC（Mann-Whitney U 秩和形式，正确处理并列值）。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # 向量化成对比较
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def compute_nll_brier(confs: np.ndarray, hits: np.ndarray) -> tuple[float, float]:
    p = np.clip(np.asarray(confs, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(hits, dtype=float)
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    return nll, brier


def risk_coverage_curve(confs: np.ndarray, hits: np.ndarray, fracs=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> list[dict]:
    order = np.argsort(-confs)  # 从高置信到低置信排序
    sorted_hits = hits[order]
    sorted_confs = confs[order]
    n = len(confs)
    out = []
    for f in fracs:
        k = max(1, int(round(f * n)))
        out.append({
            "coverage": round(k / n, 3),
            "n": k,
            "min_conf": round(float(sorted_confs[k - 1]), 4),
            "acc_25": round(float(sorted_hits[:k].mean()), 4),
            "risk": round(float(1.0 - sorted_hits[:k].mean()), 4),
        })
    return out


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(hits_a, dtype=int)
    b = np.asarray(hits_b, dtype=int)
    n10 = int(((a == 1) & (b == 0)).sum())  # A 对 B 错
    n01 = int(((a == 0) & (b == 1)).sum())  # A 错 B 对
    disc = n10 + n01
    p_val = float(binomtest(n01, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {"a_only": n10, "b_only": n01, "p_value": p_val}


def wilcoxon_paired(err_a: np.ndarray, err_b: np.ndarray) -> dict[str, Any]:
    diff = np.asarray(err_a, dtype=float) - np.asarray(err_b, dtype=float)
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) < 5:
        return {"n_nonzero": int(len(nz)), "p_value": 1.0, "median_diff_km": float(np.median(diff))}
    res = wilcoxon(nz)
    return {"n_nonzero": int(len(nz)), "p_value": float(res.pvalue), "median_diff_km": round(float(np.median(diff)), 2)}


def load_manifest(path: Path = MANIFEST_V2) -> pd.DataFrame:
    df = pd.read_csv(path)
    # 预计算 GeoCLIP 100K 库覆盖度
    if GALLERY_CSV.exists():
        g = pd.read_csv(GALLERY_CSV)
        glats, glons = g["LAT"].to_numpy(), g["LON"].to_numpy()
        ora_min, d25_cnt = [], []
        for r in df.itertuples():
            ds = haversine_km(r.true_lat, r.true_lon, glats, glons)
            ora_min.append(round(float(ds.min()), 2))
            d25_cnt.append(int((ds <= 25.0).sum()))
        df["oracle_min_km"] = ora_min
        df["gallery_cnt_25km"] = d25_cnt
        df["gallery_covered_25km"] = (df["oracle_min_km"] <= 25.0).astype(int)
    return df


def load_preds(jsonl_path: Path) -> pd.DataFrame:
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def evaluate_model(manifest_df: pd.DataFrame, preds_df: pd.DataFrame, conf_col: str = "confidence") -> dict[str, Any]:
    merged = manifest_df.merge(preds_df, on="id", how="inner")
    assert len(merged) > 0, "No overlapping IDs between manifest and predictions"

    errs = []
    top5_errs = []
    top10_errs = []
    for r in merged.itertuples():
        e = haversine_km(r.true_lat, r.true_lon, float(r.top1_lat), float(r.top1_lon))
        errs.append(e)
        topk = getattr(r, "topk", None) or []
        if topk:
            k_errs = [haversine_km(r.true_lat, r.true_lon, float(c["lat"]), float(c["lon"])) for c in topk]
            top5_errs.append(min(k_errs[:5]))
            top10_errs.append(min(k_errs[:10]))
        else:
            top5_errs.append(e)
            top10_errs.append(e)

    merged["err_km"] = errs
    merged["top5_min_km"] = top5_errs
    merged["top10_min_km"] = top10_errs
    for th in (1, 25, 200, 750, 2500):
        merged[f"hit_{th}"] = (merged["err_km"] <= th).astype(int)
    merged["recall5_25"] = (merged["top5_min_km"] <= 25.0).astype(int)
    merged["recall10_25"] = (merged["top10_min_km"] <= 25.0).astype(int)
    merged["conf_eval"] = merged[conf_col].astype(float).clip(0.0, 1.0)

    def summarize_sub(sub: pd.DataFrame, compute_ci: bool = False) -> dict[str, Any]:
        e = sub["err_km"].to_numpy()
        h25 = sub["hit_25"].to_numpy()
        h200 = sub["hit_200"].to_numpy()
        out = {
            "n": int(len(sub)),
            "median_km": round(float(np.median(e)), 2),
            "mean_km": round(float(np.mean(e)), 1),
            "p90_km": round(float(np.quantile(e, 0.90)), 1),
            "acc_1": round(float(sub["hit_1"].mean()), 4),
            "acc_25": round(float(h25.mean()), 4),
            "acc_200": round(float(h200.mean()), 4),
            "acc_750": round(float(sub["hit_750"].mean()), 4),
            "acc_2500": round(float(sub["hit_2500"].mean()), 4),
            "top5_25": round(float(sub["recall5_25"].mean()), 4),
            "top10_25": round(float(sub["recall10_25"].mean()), 4),
        }
        if compute_ci and len(sub) >= 10:
            _, med_lo, med_hi = bootstrap_ci(e, lambda a: np.median(a, axis=-1))
            _, a25_lo, a25_hi = bootstrap_ci(h25, lambda a: np.mean(a, axis=-1))
            _, a200_lo, a200_hi = bootstrap_ci(h200, lambda a: np.mean(a, axis=-1))
            out["median_ci95"] = [round(med_lo, 2), round(med_hi, 2)]
            out["acc_25_ci95"] = [round(a25_lo, 4), round(a25_hi, 4)]
            out["acc_200_ci95"] = [round(a200_lo, 4), round(a200_hi, 4)]
        return out

    confs = merged["conf_eval"].to_numpy()
    hits25 = merged["hit_25"].to_numpy()
    ece5, bins5 = compute_ece(confs, hits25, n_bins=5)
    ece10, _ = compute_ece(confs, hits25, n_bins=10)
    nll, brier = compute_nll_brier(confs, hits25)
    auroc = compute_auroc(confs, hits25)
    rho_val, rho_p = spearmanr(confs, -merged["err_km"].to_numpy())

    by_region = {reg: summarize_sub(merged[merged["region"] == reg], compute_ci=True) for reg in ("Global_Hot", "CN_Hot", "CN_NonHot") if (merged["region"] == reg).any()}
    by_tier = {t: summarize_sub(merged[merged["tier"] == t], compute_ci=False) for t in ("T1", "T2", "T3", "T4") if (merged["tier"] == t).any()}
    by_cell = {}
    for reg in ("Global_Hot", "CN_Hot", "CN_NonHot"):
        for tier in ("T1", "T2", "T3", "T4"):
            sub = merged[(merged["region"] == reg) & (merged["tier"] == tier)]
            if len(sub) > 0:
                by_cell[f"{reg}__{tier}"] = summarize_sub(sub, compute_ci=False)

    latencies = merged["latency_ms"].astype(float).to_numpy() if "latency_ms" in merged.columns else np.array([0.0])

    return {
        "overall": summarize_sub(merged, compute_ci=True),
        "calibration": {
            "mean_conf": round(float(confs.mean()), 4),
            "ece_5bin": round(ece5, 4),
            "ece_10bin": round(ece10, 4),
            "nll": round(nll, 4),
            "brier": round(brier, 4),
            "auroc_25": round(auroc, 4) if math.isfinite(auroc) else None,
            "spearman_rho": round(float(rho_val), 4) if math.isfinite(rho_val) else None,
            "spearman_p": float(rho_p) if math.isfinite(rho_p) else None,
            "bins_5": bins5,
            "risk_coverage": risk_coverage_curve(confs, hits25),
        },
        "latency": {
            "median_ms": round(float(np.median(latencies)), 1),
            "mean_ms": round(float(np.mean(latencies)), 1),
            "p90_ms": round(float(np.quantile(latencies, 0.90)), 1),
        },
        "by_region": by_region,
        "by_tier": by_tier,
        "by_cell": by_cell,
        "_df": merged,
    }


def save_eval_summary(models: dict[str, Path], out_dir: Path, manifest_path: Path = MANIFEST_V2) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)

    # 保存 Oracle 覆盖归因统计
    oracle_stats = {}
    if "oracle_min_km" in manifest.columns:
        for reg in ("ALL", "Global_Hot", "CN_Hot", "CN_NonHot"):
            sub = manifest if reg == "ALL" else manifest[manifest["region"] == reg]
            oracle_stats[reg] = {
                "n": int(len(sub)),
                "oracle_median_km": round(float(sub["oracle_min_km"].median()), 2),
                "covered_25km_pct": round(float(sub["gallery_covered_25km"].mean() * 100), 1),
                "gallery_miss_25km_n": int((sub["gallery_covered_25km"] == 0).sum()),
                "gallery_cnt_25km_median": float(sub["gallery_cnt_25km"].median()),
            }

    results = {}
    dfs = {}
    table_rows = []
    for name, path in models.items():
        if not path.exists():
            print(f"[SKIP] {name}: {path} not found")
            continue
        ev = evaluate_model(manifest, load_preds(path))
        df = ev.pop("_df")
        dfs[name] = df
        results[name] = ev

        ov = ev["overall"]
        cal = ev["calibration"]
        lat = ev["latency"]
        table_rows.append({
            "model": name,
            "n": ov["n"],
            "median_km": ov["median_km"],
            "median_ci_lo": ov.get("median_ci95", [None, None])[0],
            "median_ci_hi": ov.get("median_ci95", [None, None])[1],
            "p90_km": ov["p90_km"],
            "acc_1": round(ov["acc_1"] * 100, 1),
            "acc_25": round(ov["acc_25"] * 100, 1),
            "acc_25_lo": round(ov.get("acc_25_ci95", [0, 0])[0] * 100, 1),
            "acc_25_hi": round(ov.get("acc_25_ci95", [0, 0])[1] * 100, 1),
            "acc_200": round(ov["acc_200"] * 100, 1),
            "acc_750": round(ov["acc_750"] * 100, 1),
            "top5_25": round(ov["top5_25"] * 100, 1),
            "top10_25": round(ov["top10_25"] * 100, 1),
            "ece_5bin": cal["ece_5bin"],
            "brier": cal["brier"],
            "nll": cal["nll"],
            "auroc_25": cal["auroc_25"],
            "spearman_rho": cal["spearman_rho"],
            "latency_med_ms": lat["median_ms"],
        })
        df.to_csv(out_dir / f"detail_{name}.csv", index=False, encoding="utf-8-sig")

    # 配对显著性检验（以所有模型对基准 GeoCLIP 以及关键改进对对比）
    pairwise = {}
    pairs_to_test = [
        ("geoclip_cal", "plonk_yfcc"),
        ("geoclip_cal", "plonk_osv5m"),
        ("geoclip_cal", "streetclip"),
        ("geoclip_cal", "m4_local"),
        ("m4_local", "m4_crop_overpass"),
        ("plonk_yfcc", "ensemble_local"),
        ("m4_local", "ensemble_local"),
        ("geoclip_cal", "ensemble_local"),
        ("plonk_osv5m", "plonk_yfcc"),
    ]
    for a, b in pairs_to_test:
        if a in dfs and b in dfs:
            m = dfs[a][["id", "err_km", "hit_25", "hit_200"]].merge(
                dfs[b][["id", "err_km", "hit_25", "hit_200"]], on="id", suffixes=("_a", "_b")
            )
            pairwise[f"{a}__vs__{b}"] = {
                "n": int(len(m)),
                "mcnemar_25": mcnemar_exact(m["hit_25_a"], m["hit_25_b"]),
                "mcnemar_200": mcnemar_exact(m["hit_200_a"], m["hit_200_b"]),
                "wilcoxon_err": wilcoxon_paired(m["err_km_a"], m["err_km_b"]),
            }

    summary = {"oracle_coverage": oracle_stats, "models": results, "pairwise_tests": pairwise}
    (out_dir / "summary_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(table_rows).to_csv(out_dir / "comparison_table_v2.csv", index=False, encoding="utf-8-sig")
    print(f"Saved evaluation summary -> {out_dir / 'summary_v2.json'}")
    print(f"Saved comparison table   -> {out_dir / 'comparison_table_v2.csv'}")
    return summary
