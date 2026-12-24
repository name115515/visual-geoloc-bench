import json
import re
import time
from pathlib import Path

import numpy as np
import requests

HEADERS = {"User-Agent": "visual-geoloc-bench/1.0"}
GEOCODE_URL = "https://photon.komoot.io/api/"
MAX_PRIOR_DIST_KM = 2000.0
BIAS_SCALE = 0.5

GEO_HINT_RE = re.compile(
    r"(站|路|街|广场|鼓楼|府衙|桥|山|湖|市|县|区|大道|"
    r"\bST\.?\b|\bSTREET\b|\bAVE\.?\b|\bRD\.?\b|\bROAD\b|\bSQ\.?\b|\bSQUARE\b)",
    re.IGNORECASE,
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def geocode_with_prior(query: str, bias_lat: float, bias_lon: float):
    r = requests.get(
        GEOCODE_URL,
        headers=HEADERS,
        timeout=15,
        params={
            "q": query,
            "limit": 1,
            "lat": round(bias_lat, 4),
            "lon": round(bias_lon, 4),
            "location_bias_scale": BIAS_SCALE,
        },
    )
    time.sleep(0.5)
    if r.status_code != 200:
        raise RuntimeError(f"Photon HTTP {r.status_code}: {r.text[:160]}")
    feats = r.json().get("features", [])
    if not feats:
        return None
    hit = feats[0]
    lon, lat = hit["geometry"]["coordinates"]
    props = hit.get("properties", {})
    parts = [props.get("name"), props.get("city"), props.get("state"), props.get("country")]
    disp = ", ".join(p for p in parts if p)
    return float(lat), float(lon), disp


def main():
    base_path = Path("results/geoclip_raw.jsonl")
    ocr_cache = Path("results/ocr_texts.jsonl")
    out_path = Path("results/ocr_prior_geoclip_raw.jsonl")

    base_records = [json.loads(l) for l in open(base_path, encoding="utf-8") if l.strip()]
    ocr_map = {
        obj["id"]: obj["texts"]
        for obj in (json.loads(l) for l in open(ocr_cache, encoding="utf-8") if l.strip())
    }

    routed_fast = 0
    accepted = 0
    rejected_dist = 0
    fallback_cnt = 0

    print(f"运行实验 4E：Photon 位置偏置 (scale={BIAS_SCALE}) + 距离门控 ({MAX_PRIOR_DIST_KM:.0f} km)...")
    with open(out_path, "w", encoding="utf-8") as fout:
        for rec in base_records:
            new_rec = dict(rec)
            new_rec["model"] = "geoclip+rapidocr-photon-prior"

            if rec["region_prob_25km"] >= 0.80:
                new_rec["source"] = "geoclip_fastpath"
                routed_fast += 1
                fout.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                continue

            items = ocr_map.get(rec["id"], [])
            geo_cands = [it["text"] for it in items if GEO_HINT_RE.search(it["text"]) and len(it["text"]) <= 24]
            queries = []
            if len(geo_cands) >= 2:
                queries.append(f"{geo_cands[0]} {geo_cands[1]}")
            queries.extend(geo_cands[:2])

            hit_ok = None
            used_q = ""
            dist_to_prior = None
            for q in queries[:2]:
                res = geocode_with_prior(q, rec["top1_lat"], rec["top1_lon"])
                if res is None:
                    continue
                lat, lon, disp = res
                d = haversine_km(rec["top1_lat"], rec["top1_lon"], lat, lon)
                if d <= MAX_PRIOR_DIST_KM:
                    hit_ok = (lat, lon, disp)
                    used_q = q
                    dist_to_prior = d
                    break
                else:
                    rejected_dist += 1
                    print(
                        f"  [熔断拒绝] {rec['id']} | 查询='{q}' -> 距先验 {d:.1f} km > {MAX_PRIOR_DIST_KM:.0f} km | {disp[:40]}"
                    )

            if hit_ok is not None:
                lat, lon, disp = hit_ok
                new_rec["top1_lat"] = round(lat, 5)
                new_rec["top1_lon"] = round(lon, 5)
                new_rec["region_prob_25km"] = 0.60
                new_rec["top10"] = [{"lat": round(lat, 5), "lon": round(lon, 5), "prob": 0.60}]
                new_rec["source"] = f"ocr_prior:{used_q}"
                accepted += 1
                print(
                    f"  [采纳]     {rec['id']} | 查询='{used_q}' | 距先验 {dist_to_prior:.1f} km -> ({lat:.4f}, {lon:.4f}) | {disp[:45]}"
                )
            else:
                new_rec["source"] = "geoclip_fallback"
                fallback_cnt += 1

            fout.write(json.dumps(new_rec, ensure_ascii=False) + "\n")

    print(
        f"\n完成！快路径={routed_fast} | OCR先验采纳={accepted} | "
        f"距离熔断拒绝={rejected_dist} | 回退GeoCLIP={fallback_cnt}"
    )
    print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()
