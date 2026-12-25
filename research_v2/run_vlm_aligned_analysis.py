"""步骤 6b：把新跑出的开源模型严格切片回 v1 子集，与真实 Gemini (n=40) 与 DeepSeek-V4.1-Flash (n=22) 对齐横评。

同时验证一个高价值的路由问题：
    相比“单一 GeoCLIP reg25 >= 0.80”门控，用“本地多模型共识门控”做 VLM 快路径，
    能否在 100% 准确率前提下省下更多 VLM API 调用？
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_suite import compute_ece, haversine_km

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_V2 = ROOT / "dataset_v2" / "manifest_v2.csv"
OUT_DIR = ROOT / "results" / "study_v2"


def load_jsonl_map(path: Path) -> dict[str, dict]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                out[obj["id"]] = obj
    return out


def stats_from_errs_confs(errs: np.ndarray, confs: np.ndarray) -> dict:
    hits25 = (errs <= 25.0).astype(float)
    ece5, _ = compute_ece(confs, hits25, n_bins=5)
    return {
        "n": int(len(errs)),
        "median_km": round(float(np.median(errs)), 2),
        "p90_km": round(float(np.quantile(errs, 0.90)), 1),
        "acc_25": round(float(hits25.mean() * 100), 1),
        "acc_200": round(float((errs <= 200.0).mean() * 100), 1),
        "acc_750": round(float((errs <= 750.0).mean() * 100), 1),
        "mean_conf": round(float(confs.mean() * 100), 1),
        "ece_5bin": round(ece5, 4),
    }


def main():
    mv2 = pd.read_csv(MANIFEST_V2)
    v1_rows = mv2[mv2["v1_id"].notna() & (mv2["v1_id"].astype(str) != "")].copy()
    v1_to_v2 = dict(zip(v1_rows["v1_id"].astype(str), v1_rows["id"].astype(str)))

    # 加载全部 v2 本地模型预测
    local_models = {
        "geoclip_cal": load_jsonl_map(OUT_DIR / "geoclip_cal_v1ts.jsonl"),
        "plonk_yfcc": load_jsonl_map(OUT_DIR / "plonk_yfcc.jsonl"),
        "plonk_osv5m": load_jsonl_map(OUT_DIR / "plonk_osv5m.jsonl"),
        "streetclip": load_jsonl_map(OUT_DIR / "streetclip.jsonl"),
        "m4_local": load_jsonl_map(OUT_DIR / "m4_local.jsonl"),
        "m4_crop_overpass": load_jsonl_map(OUT_DIR / "m4_crop_overpass.jsonl"),
        "ensemble_local": load_jsonl_map(OUT_DIR / "ensemble_local.jsonl"),
    }

    # ---------- 对齐 1: n=40 vs Gemini 真实盲测 ----------
    gem_df = pd.read_csv(ROOT / "results" / "four_way_gemini_40.csv").set_index("id")
    aligned_40 = {}
    for mname, mmap in local_models.items():
        errs, confs = [], []
        for r in v1_rows.itertuples():
            p = mmap[r.id]
            errs.append(haversine_km(r.true_lat, r.true_lon, p["top1_lat"], p["top1_lon"]))
            confs.append(float(p["confidence"]))
        aligned_40[mname] = stats_from_errs_confs(np.array(errs), np.array(confs))

    # Gemini zero-shot & GeoCLIP-routed Gemini
    aligned_40["gemini_zero"] = stats_from_errs_confs(
        gem_df.loc[v1_rows["v1_id"], "gem_km"].to_numpy(dtype=float),
        gem_df.loc[v1_rows["v1_id"], "gem_conf"].to_numpy(dtype=float),
    )
    aligned_40["geoclip_routed_gemini"] = stats_from_errs_confs(
        gem_df.loc[v1_rows["v1_id"], "routed_km"].to_numpy(dtype=float),
        gem_df.loc[v1_rows["v1_id"], "routed_conf"].to_numpy(dtype=float),
    )

    # 新策略测试: 用 Local Ensemble 快路径 (>=0.80) 或 Geo+PLONK 共识 (<=25km & conf>=0.65) 路由 Gemini
    r_ens_errs, r_ens_confs = [], []
    fast_n_ens = 0
    fast_hit_ens = 0
    fast_n_geo = 0
    fast_hit_geo = 0
    for r in v1_rows.itertuples():
        g = local_models["geoclip_cal"][r.id]
        pl = local_models["plonk_yfcc"][r.id]
        ens = local_models["ensemble_local"][r.id]
        gem_e = float(gem_df.loc[r.v1_id, "gem_km"])
        gem_c = float(gem_df.loc[r.v1_id, "gem_conf"])
        ens_e = haversine_km(r.true_lat, r.true_lon, ens["top1_lat"], ens["top1_lon"])
        g_e = haversine_km(r.true_lat, r.true_lon, g["top1_lat"], g["top1_lon"])
        if g["confidence"] >= 0.80:
            fast_n_geo += 1
            fast_hit_geo += int(g_e <= 25.0)
        d_gp = haversine_km(g["top1_lat"], g["top1_lon"], pl["top1_lat"], pl["top1_lon"])
        use_fast = (ens["confidence"] >= 0.80) or (d_gp <= 25.0 and min(g["confidence"], pl["confidence"]) >= 0.25)
        if use_fast:
            fast_n_ens += 1
            fast_hit_ens += int(ens_e <= 25.0)
            r_ens_errs.append(ens_e)
            r_ens_confs.append(ens["confidence"])
        else:
            r_ens_errs.append(gem_e)
            r_ens_confs.append(gem_c)

    aligned_40["ensemble_routed_gemini"] = stats_from_errs_confs(np.array(r_ens_errs), np.array(r_ens_confs))

    # ---------- 对齐 2: n=22 vs DeepSeek-V4.1-Flash 真实盲测 ----------
    ds_path = ROOT / "results" / "vlm_DeepSeek-V4.1-Flash_zero_raw.jsonl"
    aligned_22 = {}
    if ds_path.exists():
        ds_map = load_jsonl_map(ds_path)
        ds_ids = [vid for vid in ds_map.keys() if vid in v1_to_v2]
        sub_v1 = v1_rows[v1_rows["v1_id"].isin(ds_ids)]
        for mname, mmap in local_models.items():
            errs, confs = [], []
            for r in sub_v1.itertuples():
                p = mmap[r.id]
                errs.append(haversine_km(r.true_lat, r.true_lon, p["top1_lat"], p["top1_lon"]))
                confs.append(float(p["confidence"]))
            aligned_22[mname] = stats_from_errs_confs(np.array(errs), np.array(confs))

        ds_errs = [haversine_km(r.true_lat, r.true_lon, ds_map[r.v1_id]["top1_lat"], ds_map[r.v1_id]["top1_lon"]) for r in sub_v1.itertuples()]
        ds_confs = [float(ds_map[r.v1_id]["top1_prob"]) for r in sub_v1.itertuples()]
        aligned_22["deepseek_v41_flash_zero"] = stats_from_errs_confs(np.array(ds_errs), np.array(ds_confs))

        # 同时放 Gemini 在这 22 张子集上的表现做横向参照
        g22_errs = [float(gem_df.loc[r.v1_id, "gem_km"]) for r in sub_v1.itertuples()]
        g22_confs = [float(gem_df.loc[r.v1_id, "gem_conf"]) for r in sub_v1.itertuples()]
        aligned_22["gemini_zero"] = stats_from_errs_confs(np.array(g22_errs), np.array(g22_confs))

    out = {
        "aligned_n40": aligned_40,
        "routing_savings_n40": {
            "geoclip_fastpath_n": fast_n_geo,
            "geoclip_fastpath_pct": round(fast_n_geo / 40 * 100, 1),
            "geoclip_fastpath_acc25": round(fast_hit_geo / max(1, fast_n_geo) * 100, 1),
            "ensemble_fastpath_n": fast_n_ens,
            "ensemble_fastpath_pct": round(fast_n_ens / 40 * 100, 1),
            "ensemble_fastpath_acc25": round(fast_hit_ens / max(1, fast_n_ens) * 100, 1),
        },
        "aligned_n22": aligned_22,
    }
    out_p = OUT_DIR / "vlm_aligned_summary.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
