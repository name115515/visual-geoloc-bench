"""汇总全部 11 组模型预测结果，输出主表、3 地域拆解、配对显著性检验与典型翻盘/翻车案例。"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research_v2"))

from eval_suite import save_eval_summary

STUDY_DIR = ROOT / "results" / "study_v2"


def main():
    models = {
        "geoclip_raw_top1": STUDY_DIR / "geoclip_raw_top1.jsonl",
        "geoclip_reg25_t1": STUDY_DIR / "geoclip_reg25_t1.jsonl",
        "geoclip_cal_v1ts": STUDY_DIR / "geoclip_cal_v1ts.jsonl",
        "geoclip_cal": STUDY_DIR / "geoclip_cal.jsonl",
        "plonk_yfcc": STUDY_DIR / "plonk_yfcc.jsonl",
        "plonk_osv5m": STUDY_DIR / "plonk_osv5m.jsonl",
        "streetclip": STUDY_DIR / "streetclip.jsonl",
        "streetclip_hier": STUDY_DIR / "streetclip_hier.jsonl",
        "m4_local": STUDY_DIR / "m4_local.jsonl",
        "m4_crop_overpass": STUDY_DIR / "m4_crop_overpass.jsonl",
        "ensemble_local": STUDY_DIR / "ensemble_local.jsonl",
    }
    summary = save_eval_summary(models, STUDY_DIR)

    print("\n=== ORACLE COVERAGE (GeoCLIP 100K Gallery) ===")
    for reg, st in summary["oracle_coverage"].items():
        print(
            f"  {reg:10s} (n={st['n']:3d}) | Oracle_med={st['oracle_median_km']:5.2f}km | "
            f"<=25km={st['covered_25km_pct']:5.1f}% | Miss={st['gallery_miss_25km_n']:2d} | "
            f"Med_cnt_25km={st['gallery_cnt_25km_median']:.1f}"
        )

    print("\n=== OVERALL COMPARISON TABLE (n=120) ===")
    tbl = pd.read_csv(STUDY_DIR / "comparison_table_v2.csv")
    print(tbl.to_string(index=False))

    print("\n=== BY REGION (Acc@25 / Acc@200 / Median km) ===")
    for m in ("geoclip_cal", "plonk_yfcc", "plonk_osv5m", "streetclip", "m4_local", "m4_crop_overpass", "ensemble_local"):
        if m not in summary["models"]:
            continue
        print(f"  [{m}]")
        for reg in ("Global_Hot", "CN_Hot", "CN_NonHot"):
            d = summary["models"][m]["by_region"][reg]
            print(
                f"    {reg:10s} | med={d['median_km']:6.1f}km | p90={d['p90_km']:6.1f}km | "
                f"Acc@25={d['acc_25']*100:5.1f}% | Acc@200={d['acc_200']*100:5.1f}% | Acc@750={d['acc_750']*100:5.1f}%"
            )

    print("\n=== BY TIER (Acc@25 / Median km) ===")
    for m in ("geoclip_cal", "plonk_yfcc", "plonk_osv5m", "streetclip", "m4_crop_overpass", "ensemble_local"):
        if m not in summary["models"]:
            continue
        parts = []
        for t in ("T1", "T2", "T3", "T4"):
            d = summary["models"][m]["by_tier"][t]
            parts.append(f"{t}={d['acc_25']*100:4.1f}%({d['median_km']:.0f}km)")
        print(f"  {m:17s} | " + " | ".join(parts))

    print("\n=== PAIRWISE SIGNIFICANCE TESTS ===")
    for pair, d in summary["pairwise_tests"].items():
        mc25 = d["mcnemar_25"]
        mc200 = d["mcnemar_200"]
        wx = d["wilcoxon_err"]
        print(
            f"  {pair:34s} | Acc@25 (+B={mc25['b_only']}, +A={mc25['a_only']}, p={mc25['p_value']:.4g}) | "
            f"Acc@200 (+B={mc200['b_only']}, +A={mc200['a_only']}, p={mc200['p_value']:.4g}) | "
            f"Wilcoxon p={wx['p_value']:.4g}"
        )

    # 提取跨范式差异最大的典型案例，供报告解剖（100% 来自实测 detail CSV）
    print("\n=== REPRESENTATIVE CASES ===")
    df_g = pd.read_csv(STUDY_DIR / "detail_geoclip_cal.csv").set_index("id")
    df_p = pd.read_csv(STUDY_DIR / "detail_plonk_yfcc.csv").set_index("id")
    df_o = pd.read_csv(STUDY_DIR / "detail_plonk_osv5m.csv").set_index("id")
    df_s = pd.read_csv(STUDY_DIR / "detail_streetclip.csv").set_index("id")
    df_m = pd.read_csv(STUDY_DIR / "detail_m4_local.csv").set_index("id")
    df_mp = pd.read_csv(STUDY_DIR / "detail_m4_crop_overpass.csv").set_index("id")
    df_e = pd.read_csv(STUDY_DIR / "detail_ensemble_local.csv").set_index("id")

    case_rows = []
    for vid in df_g.index:
        case_rows.append({
            "id": vid,
            "region": df_g.loc[vid, "region"],
            "tier": df_g.loc[vid, "tier"],
            "place_zh": df_g.loc[vid, "place_zh"],
            "oracle_km": float(df_g.loc[vid, "oracle_min_km"]),
            "geo_km": float(df_g.loc[vid, "err_km"]),
            "plonk_y_km": float(df_p.loc[vid, "err_km"]),
            "plonk_o_km": float(df_o.loc[vid, "err_km"]),
            "street_km": float(df_s.loc[vid, "err_km"]),
            "m4_km": float(df_m.loc[vid, "err_km"]),
            "m4_src": str(df_m.loc[vid, "source"]),
            "plus_km": float(df_mp.loc[vid, "err_km"]),
            "plus_src": str(df_mp.loc[vid, "source"]),
            "ens_km": float(df_e.loc[vid, "err_km"]),
            "ens_src": str(df_e.loc[vid, "source"]),
        })
    cdf = pd.DataFrame(case_rows)
    cdf.to_csv(STUDY_DIR / "cases_matrix_v2.csv", index=False, encoding="utf-8-sig")

    print("\n-- Top 6: PLONK-YFCC wins big over GeoCLIP --")
    cdf["plonk_gain"] = cdf["geo_km"] - cdf["plonk_y_km"]
    print(cdf.sort_values("plonk_gain", ascending=False).head(6)[["id","region","tier","place_zh","oracle_km","geo_km","plonk_y_km","ens_km"]].to_string(index=False))

    print("\n-- Top 6: GeoCLIP wins big over PLONK-YFCC --")
    print(cdf.sort_values("plonk_gain", ascending=True).head(6)[["id","region","tier","place_zh","oracle_km","geo_km","plonk_y_km","ens_km"]].to_string(index=False))

    print("\n-- Top 8: Symbolic OCR / CropZoom / Overpass rescues vs GeoCLIP --")
    sym_rescued = cdf[cdf["plus_src"].isin(["ocr_geocoded", "ocr_consensus", "overpass_intersection"])].copy()
    sym_rescued["sym_gain"] = sym_rescued["geo_km"] - sym_rescued["plus_km"]
    print(sym_rescued.sort_values("sym_gain", ascending=False).head(12)[["id","region","tier","place_zh","geo_km","m4_km","m4_src","plus_km","plus_src"]].to_string(index=False))
    print(f"Total symbolic hits in M4+: {len(sym_rescued)} (hits<=25km: {int((sym_rescued['plus_km']<=25).sum())})")

    print("\n-- Top 6: Worst Ensemble failures --")
    print(cdf.sort_values("ens_km", ascending=False).head(6)[["id","region","tier","place_zh","oracle_km","geo_km","plonk_y_km","plonk_o_km","street_km","ens_km","ens_src"]].to_string(index=False))


if __name__ == "__main__":
    main()
