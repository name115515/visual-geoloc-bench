import json
import re
import time
from pathlib import Path

import requests
from rapidocr_onnxruntime import RapidOCR

HEADERS = {"User-Agent": "visual-geoloc-bench/1.0"}
GEOCODE_URL = "https://photon.komoot.io/api/"

GEO_HINT_RE = re.compile(
    r"(站|路|街|广场|鼓楼|府衙|桥|山|湖|市|县|区|大道|"
    r"\bST\.?\b|\bSTREET\b|\bAVE\.?\b|\bRD\.?\b|\bROAD\b|\bSQ\.?\b|\bSQUARE\b)",
    re.IGNORECASE,
)


def extract_texts(ocr: RapidOCR, img_path: Path):
    result, _ = ocr(str(img_path))
    items = []
    for item in (result or []):
        box, text, score = item
        text = text.strip()
        score = float(score)
        if score < 0.65 or len(text) < 2:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        items.append({"text": text, "score": round(score, 3), "area": round(area, 1)})
    items.sort(key=lambda x: x["area"] * x["score"], reverse=True)
    return items


def geocode(query: str):
    try:
        r = requests.get(
            GEOCODE_URL,
            headers=HEADERS,
            timeout=15,
            params={"q": query, "limit": 1},
        )
        time.sleep(0.5)
        if r.status_code != 200:
            return None
        feats = r.json().get("features", [])
        if not feats:
            return None
        hit = feats[0]
        lon, lat = hit["geometry"]["coordinates"]
        props = hit.get("properties", {})
        parts = [props.get("name"), props.get("city"), props.get("state"), props.get("country")]
        disp = ", ".join(p for p in parts if p)
        return float(lat), float(lon), disp
    except Exception:
        return None


def main():
    img_dir = Path("dataset/images")
    base_path = Path("results/geoclip_raw.jsonl")
    ocr_cache = Path("results/ocr_texts.jsonl")
    out_path = Path("results/ocr_geoclip_raw.jsonl")

    base_records = [json.loads(line) for line in open(base_path, encoding="utf-8") if line.strip()]

    print("第 1 阶段：运行本地 RapidOCR 提取全部 40 张图的文字...")
    ocr = RapidOCR()
    ocr_map = {}
    with open(ocr_cache, "w", encoding="utf-8") as focr:
        for idx, rec in enumerate(base_records, start=1):
            img_path = img_dir / rec["filename"]
            items = extract_texts(ocr, img_path)
            ocr_map[rec["id"]] = items
            focr.write(json.dumps({"id": rec["id"], "texts": items}, ensure_ascii=False) + "\n")
            if idx % 10 == 0 or idx == len(base_records):
                print(f"  OCR 进度: {idx}/{len(base_records)}")

    print("\n第 2 阶段：对低置信度样本 (reg25 < 0.80) 执行地理编码...")
    routed_fast = 0
    ocr_rescued = 0
    fallback_cnt = 0

    with open(out_path, "w", encoding="utf-8") as fout:
        for rec in base_records:
            new_rec = dict(rec)
            new_rec["model"] = "geoclip+rapidocr-photon"

            if rec["region_prob_25km"] >= 0.80:
                new_rec["source"] = "geoclip_fastpath"
                routed_fast += 1
                fout.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                continue

            items = ocr_map[rec["id"]]
            geo_cands = [it["text"] for it in items if GEO_HINT_RE.search(it["text"]) and len(it["text"]) <= 24]
            queries = []
            if len(geo_cands) >= 2:
                queries.append(f"{geo_cands[0]} {geo_cands[1]}")
            queries.extend(geo_cands[:2])

            hit = None
            used_q = ""
            for q in queries[:2]:
                res = geocode(q)
                if res is not None:
                    hit = res
                    used_q = q
                    break

            if hit is not None:
                lat, lon, disp = hit
                new_rec["top1_lat"] = round(lat, 5)
                new_rec["top1_lon"] = round(lon, 5)
                new_rec["region_prob_25km"] = 0.60
                new_rec["top10"] = [{"lat": round(lat, 5), "lon": round(lon, 5), "prob": 0.60}]
                new_rec["source"] = f"ocr:{used_q}"
                ocr_rescued += 1
                print(f"  [OCR命中] {rec['id']} | 查询='{used_q}' -> ({lat:.4f}, {lon:.4f}) | {disp[:45]}")
            else:
                new_rec["source"] = "geoclip_fallback"
                fallback_cnt += 1
                if items:
                    preview = ", ".join(it["text"] for it in items[:3])
                    print(f"  [回退]    {rec['id']} | 读到文字但未查到地名: {preview[:50]}")

            fout.write(json.dumps(new_rec, ensure_ascii=False) + "\n")

    print(f"\n完成！快路径={routed_fast} | OCR改写={ocr_rescued} | 回退GeoCLIP={fallback_cnt}")
    print(f"结果已保存: {out_path}")
    print(f"OCR缓存已保存: {ocr_cache}")


if __name__ == "__main__":
    main()
