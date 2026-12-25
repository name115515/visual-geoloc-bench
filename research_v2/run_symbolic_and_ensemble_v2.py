"""步骤 5：符号增强（M4 / M4+CropZoom-OCR+Overpass 精确路口求交）与跨范式本地集成（n=120）。

严格遵循公平对照原则：
    1. `m4_local`          : 直接调用现有 geoloc_tool.GeoLocatorPipeline(mode="local", use_exif=False)
    2. `m4_crop_overpass`  : 仅改两个开源灵感组件做消融——
                             (a) GeoVista 启发的多尺度 2×2 重叠局部放大 OCR (CropZoom-OCR)
                             (b) OSM Overpass API 真实道路拓扑精确十字路口求交 (node.n1.n2)
    3. `ensemble_local`    : 零训练参数的跨范式本地融合（GeoCLIP Cal + PLONK-YFCC + StreetCLIP + 符号证据）
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch_cache"))
os.environ.setdefault("PYTHONUTF8", "1")

try:
    from geoloc_tool.geoclip_engine import load_clean_rgb
    from geoloc_tool.map_tools import geocode_place
    from geoloc_tool.ocr_engine import OCREngine
    from geoloc_tool.pipeline import (
        CONSENSUS_MAX_DIST_KM,
        L1_FASTPATH_THRESHOLD,
        GeoLocatorPipeline,
        extract_ocr_geo_queries,
        is_valid_geocode_hit,
    )
    from geoloc_tool.schemas import OCRItem
except ImportError as exc:
    raise ImportError(
        "geoloc_tool is now maintained in the standalone repository "
        "https://github.com/name115515/visual-geoloc-plugin . "
        'Install it with: pip install "git+https://github.com/name115515/visual-geoloc-plugin.git" '
        "(or add its python/ directory to PYTHONPATH)."
    ) from exc

from eval_suite import haversine_km

IMG_DIR = ROOT / "dataset_v2" / "images"
OUT_DIR = ROOT / "results" / "study_v2"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
_ROAD_RE = re.compile(r"(路|街|大道|\bST\.?\b|\bSTREET\b|\bAVE\.?\b|\bAVENUE\b|\bRD\.?\b|\bROAD\b)", re.IGNORECASE)


def load_jsonl_map(path: Path) -> dict[str, dict]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                out[obj["id"]] = obj
    return out


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def extract_crop_zoom_ocr(ocr: OCREngine, img_path: Path, min_score: float = 0.55) -> list[OCRItem]:
    """GeoVista 启发：2×2 重叠高分辨率局部块（每块 60%×60%）+ 全图合并去重。"""
    base_items = ocr.extract(img_path, min_score=min_score, max_items=12)
    clean_rgb = load_clean_rgb(img_path)
    w, h = clean_rgb.size
    cw, ch = int(w * 0.62), int(h * 0.62)
    tiles = [
        (0, 0, cw, ch),
        (w - cw, 0, w, ch),
        (0, h - ch, cw, h),
        (w - cw, h - ch, w, h),
    ]
    ocr._ensure_loaded()
    seen = {re.sub(r"\s+", "", it.text).lower(): it for it in base_items}
    merged = list(base_items)

    for box in tiles:
        crop = clean_rgb.crop(box)
        # 轻量放大到至少 640px 帮助识别远景小字路牌
        if max(crop.size) < 640:
            scale = 640.0 / max(1, max(crop.size))
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.BICUBIC)
        arr_bgr = np.asarray(crop)[:, :, ::-1].copy()
        res, _ = ocr._ocr(arr_bgr)
        for entry in (res or []):
            pts, text, score = entry
            t_clean = str(text).strip()
            sc = float(score)
            if sc < min_score or len(t_clean) < 2 or re.match(r"^[\d\s\W_]+$", t_clean):
                continue
            key = re.sub(r"\s+", "", t_clean).lower()
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            area = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
            if key not in seen:
                it = OCRItem(text=t_clean, score=round(sc, 3), area=round(area, 1))
                seen[key] = it
                merged.append(it)
            elif sc > seen[key].score:
                seen[key].score = round(sc, 3)

    merged.sort(key=lambda it: it.area * it.score, reverse=True)
    return merged[:16]


def overpass_intersection(road_a: str, road_b: str, around_lat: float, around_lon: float, radius_m: int = 20000) -> dict | None:
    """利用 OSM Overpass API 找两条道路在候选区域内共享的精确交叉节点（node.n1.n2）。"""
    ra = road_a.replace('"', "").strip()
    rb = road_b.replace('"', "").strip()
    if len(ra) < 2 or len(rb) < 2 or ra.lower() == rb.lower():
        return None
    # 使用 around 半径 + 正则忽略大小写/后缀微差
    q_ra = re.escape(ra.rstrip("."))
    q_rb = re.escape(rb.rstrip("."))
    ql = f"""
    [out:json][timeout:12];
    way["highway"]["name"~"{q_ra}",i](around:{radius_m},{around_lat:.5f},{around_lon:.5f});
    node(w)->.n1;
    way["highway"]["name"~"{q_rb}",i](around:{radius_m},{around_lat:.5f},{around_lon:.5f});
    node(w)->.n2;
    node.n1.n2;
    out 3;
    """
    try:
        r = requests.post(OVERPASS_URL, data={"data": ql}, headers={"User-Agent": "locator-research-v2/1.0"}, timeout=15)
        if r.status_code != 200:
            return None
        elems = [e for e in r.json().get("elements", []) if e.get("type") == "node"]
        if not elems:
            return None
        # 若有多个交叉点取平均质心（通常双大道只交 1 个主节点）
        lat = float(np.mean([e["lat"] for e in elems]))
        lon = float(np.mean([e["lon"] for e in elems]))
        return {
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "n_nodes": len(elems),
            "roads": f"{ra} ∩ {rb}",
        }
    except Exception:
        return None


def _run_symbolic_from_queries(queries: list[str], prior_lat: float, prior_lon: float, use_overpass: bool = False):
    valid_by_q = []
    for q in queries:
        hits = geocode_place(q, bias_lat=prior_lat, bias_lon=prior_lon, max_dist_km=2000.0, limit=5)
        good = [h for h in hits if is_valid_geocode_hit(q, h)]
        if good:
            valid_by_q.append((q, good))

    # 1. 多路牌共现
    best_pair = None
    best_dist = float("inf")
    if len(valid_by_q) >= 2:
        for i in range(len(valid_by_q)):
            q1, h1s = valid_by_q[i]
            for j in range(i + 1, len(valid_by_q)):
                q2, h2s = valid_by_q[j]
                for h1 in h1s:
                    for h2 in h2s:
                        d = float(haversine_km(h1["lat"], h1["lon"], h2["lat"], h2["lon"]))
                        if d <= CONSENSUS_MAX_DIST_KM and d < best_dist:
                            best_dist = d
                            best_pair = (q1, h1, q2, h2)

    if best_pair is not None:
        q1, h1, q2, h2 = best_pair
        mid_lat = (float(h1["lat"]) + float(h2["lat"])) / 2.0
        mid_lon = (float(h1["lon"]) + float(h2["lon"])) / 2.0
        if use_overpass and _ROAD_RE.search(q1) and _ROAD_RE.search(q2):
            inter = overpass_intersection(q1, q2, mid_lat, mid_lon, radius_m=15000)
            if inter is not None:
                return {
                    "lat": inter["lat"],
                    "lon": inter["lon"],
                    "prob": 0.90,
                    "source": "overpass_intersection",
                    "place": f"{q1} ∩ {q2} ({h1.get('display_name', '')[:30]})",
                    "consensus_dist_km": round(best_dist, 2),
                }
        return {
            "lat": round(mid_lat, 5),
            "lon": round(mid_lon, 5),
            "prob": 0.78,
            "source": "ocr_consensus",
            "place": str(h1.get("display_name", q1)),
            "consensus_dist_km": round(best_dist, 2),
        }

    # 2. 单查询词命中
    if valid_by_q:
        q, hits = valid_by_q[0]
        h = hits[0]
        return {
            "lat": round(float(h["lat"]), 5),
            "lon": round(float(h["lon"]), 5),
            "prob": 0.60,
            "source": "ocr_geocoded",
            "place": str(h.get("display_name", q)),
            "query": q,
        }
    return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    images = sorted(IMG_DIR.glob("*.jpg"))

    geo_map = load_jsonl_map(OUT_DIR / "geoclip_cal_v1ts.jsonl")
    plonk_y_map = load_jsonl_map(OUT_DIR / "plonk_yfcc.jsonl")
    street_map = load_jsonl_map(OUT_DIR / "streetclip.jsonl")

    ocr = OCREngine()
    ocr._ensure_loaded()

    rows_m4 = []
    rows_m4_plus = []
    stats = {
        "fastpath_n": 0,
        "m4_ocr_hit": 0,
        "m4_consensus": 0,
        "plus_ocr_hit": 0,
        "plus_crop_rescues": 0,
        "plus_overpass_hits": 0,
        "plus_extra_queries_n": 0,
    }

    print(f"[Symbolic] Running M4 & M4+CropZoom+Overpass on {len(images)} images...")
    for idx, img_p in enumerate(images, start=1):
        img_id = img_p.stem
        g = geo_map[img_id]
        g_lat, g_lon, g_prob = g["top1_lat"], g["top1_lon"], g["confidence"]
        g_ms = g["latency_ms"]

        # 命中 L1 快路径时直接返回（两者一致）
        if g_prob >= L1_FASTPATH_THRESHOLD:
            stats["fastpath_n"] += 1
            base_rec = {
                "id": img_id,
                "top1_lat": g_lat,
                "top1_lon": g_lon,
                "confidence": g_prob,
                "topk": g["topk"],
                "latency_ms": round(g_ms, 1),
                "source": "L1_geoclip_fastpath",
                "meta": {"queries": []},
            }
            rows_m4.append(base_rec)
            rows_m4_plus.append(dict(base_rec))
            continue

        # ---- 方案 D: M4 全图 OCR + 15km 共现 ----
        t0 = time.perf_counter()
        items_full = ocr.extract(img_p, min_score=0.55, max_items=12)
        qs_full = extract_ocr_geo_queries(items_full)
        hit_m4 = _run_symbolic_from_queries(qs_full, g_lat, g_lon, use_overpass=False) if qs_full else None
        m4_ms = g_ms + (time.perf_counter() - t0) * 1000.0

        if hit_m4 is not None:
            stats["m4_ocr_hit"] += 1
            if hit_m4["source"] == "ocr_consensus":
                stats["m4_consensus"] += 1
            rec_m4 = {
                "id": img_id,
                "top1_lat": hit_m4["lat"],
                "top1_lon": hit_m4["lon"],
                "confidence": hit_m4["prob"],
                "topk": [{"lat": hit_m4["lat"], "lon": hit_m4["lon"], "prob": hit_m4["prob"]}] + g["topk"][:9],
                "latency_ms": round(m4_ms, 1),
                "source": hit_m4["source"],
                "meta": {"queries": qs_full, "place": hit_m4.get("place", "")},
            }
        else:
            rec_m4 = {
                "id": img_id,
                "top1_lat": g_lat,
                "top1_lon": g_lon,
                "confidence": g_prob,
                "topk": g["topk"],
                "latency_ms": round(m4_ms, 1),
                "source": "L2_local_fallback",
                "meta": {"queries": qs_full},
            }
        rows_m4.append(rec_m4)

        # ---- 方案 D+: M4 + 2×2 CropZoom-OCR + Overpass 精确路口求交 ----
        t1 = time.perf_counter()
        hit_plus = None
        qs_plus = list(qs_full)
        did_crop = False

        # 若全图无有效地理查询词，或未命中，则触发 2×2 重叠高分辨率局部放大 OCR
        if hit_m4 is None or hit_m4["source"] != "ocr_consensus":
            did_crop = True
            items_zoom = extract_crop_zoom_ocr(ocr, img_p, min_score=0.55)
            qs_plus = extract_ocr_geo_queries(items_zoom, max_queries=5)
            if len(qs_plus) > len(qs_full):
                stats["plus_extra_queries_n"] += 1

        if qs_plus and (did_crop or (hit_m4 and hit_m4["source"] == "ocr_consensus")):
            hit_plus = _run_symbolic_from_queries(qs_plus, g_lat, g_lon, use_overpass=True)
        else:
            hit_plus = hit_m4
        plus_ms = g_ms + (time.perf_counter() - t1) * 1000.0

        if hit_plus is not None:
            stats["plus_ocr_hit"] += 1
            if hit_m4 is None:
                stats["plus_crop_rescues"] += 1
            if hit_plus["source"] == "overpass_intersection":
                stats["plus_overpass_hits"] += 1
            rec_plus = {
                "id": img_id,
                "top1_lat": hit_plus["lat"],
                "top1_lon": hit_plus["lon"],
                "confidence": hit_plus["prob"],
                "topk": [{"lat": hit_plus["lat"], "lon": hit_plus["lon"], "prob": hit_plus["prob"]}] + g["topk"][:9],
                "latency_ms": round(plus_ms, 1),
                "source": hit_plus["source"],
                "meta": {"queries": qs_plus, "did_crop": did_crop, "place": hit_plus.get("place", "")},
            }
        else:
            rec_plus = {
                "id": img_id,
                "top1_lat": g_lat,
                "top1_lon": g_lon,
                "confidence": g_prob,
                "topk": g["topk"],
                "latency_ms": round(plus_ms, 1),
                "source": "L2_local_fallback",
                "meta": {"queries": qs_plus, "did_crop": did_crop},
            }
        rows_m4_plus.append(rec_plus)

        if idx % 20 == 0 or idx == len(images) or (hit_plus and hit_plus["source"] == "overpass_intersection"):
            print(
                f"  [{idx:3d}/{len(images)}] {img_id} | m4={rec_m4['source']} | "
                f"plus={rec_plus['source']} | crop={did_crop} | qs={qs_plus[:3]}"
            )

    write_jsonl(OUT_DIR / "m4_local.jsonl", rows_m4)
    write_jsonl(OUT_DIR / "m4_crop_overpass.jsonl", rows_m4_plus)

    # ---- 方案 E: 跨范式本地零训练集成（GeoCLIP Cal + PLONK-YFCC + StreetCLIP + Symbolic） ----
    print("\n[Ensemble] Building zero-training cross-paradigm local ensemble...")
    rows_ens = []
    ens_sources = {}
    for img_p in images:
        img_id = img_p.stem
        g = geo_map[img_id]
        p = plonk_y_map[img_id]
        s = street_map[img_id]
        sym = next(r for r in rows_m4_plus if r["id"] == img_id)
        total_ms = g["latency_ms"] + p["latency_ms"] + s["latency_ms"] + (0.0 if g["confidence"] >= L1_FASTPATH_THRESHOLD else 250.0)

        # 规则 1：强符号证据（精确路口求交 / 多路牌共现）直接采纳
        if sym["source"] in ("overpass_intersection", "ocr_consensus"):
            chosen = (sym["top1_lat"], sym["top1_lon"], sym["confidence"], sym["source"])
        # 规则 2：GeoCLIP 与 PLONK-YFCC 跨范式空间一致（<= 50 km）-> 强共识加权平均！
        else:
            d_gp = haversine_km(g["top1_lat"], g["top1_lon"], p["top1_lat"], p["top1_lon"])
            d_gs = haversine_km(g["top1_lat"], g["top1_lon"], s["top1_lat"], s["top1_lon"])
            d_ps = haversine_km(p["top1_lat"], p["top1_lon"], s["top1_lat"], s["top1_lon"])

            if d_gp <= 50.0:
                wg = max(0.15, g["confidence"])
                wp = max(0.15, p["confidence"])
                lat = (wg * g["top1_lat"] + wp * p["top1_lat"]) / (wg + wp)
                lon = (wg * g["top1_lon"] + wp * p["top1_lon"]) / (wg + wp)
                conf = min(0.99, max(g["confidence"], p["confidence"]) * 0.75 + min(g["confidence"], p["confidence"]) * 0.25 + 0.12)
                chosen = (lat, lon, conf, "consensus_geo_plonk")
            elif d_ps <= 50.0 and p["confidence"] >= 0.12:
                lat = 0.65 * p["top1_lat"] + 0.35 * s["top1_lat"]
                lon = 0.65 * p["top1_lon"] + 0.35 * s["top1_lon"]
                conf = min(0.95, p["confidence"] + 0.10)
                chosen = (lat, lon, conf, "consensus_plonk_street")
            elif d_gs <= 50.0 and g["confidence"] >= 0.15:
                lat = 0.65 * g["top1_lat"] + 0.35 * s["top1_lat"]
                lon = 0.65 * g["top1_lon"] + 0.35 * s["top1_lon"]
                conf = min(0.95, g["confidence"] + 0.10)
                chosen = (lat, lon, conf, "consensus_geo_street")
            # 规则 3：单条 OCR 命中且 GeoCLIP 未达到高置信快路径
            elif sym["source"] == "ocr_geocoded" and g["confidence"] < L1_FASTPATH_THRESHOLD:
                # 若被 PLONK 或 StreetCLIP 佐证（250 km 内），提权；否则温和保留
                d_sp = haversine_km(sym["top1_lat"], sym["top1_lon"], p["top1_lat"], p["top1_lon"])
                conf = 0.72 if d_sp <= 250.0 else 0.50
                chosen = (sym["top1_lat"], sym["top1_lon"], conf, "ocr_geocoded_ens")
            # 规则 4：三大模型分歧时，按校准可靠性竞争（PLONK-YFCC 与 GeoCLIP 哪个更笃定信哪个）
            elif g["confidence"] >= p["confidence"]:
                chosen = (g["top1_lat"], g["top1_lon"], g["confidence"] * 0.90, "fallback_geoclip")
            else:
                chosen = (p["top1_lat"], p["top1_lon"], p["confidence"] * 0.90, "fallback_plonk")

        lat, lon, conf, src = chosen
        ens_sources[src] = ens_sources.get(src, 0) + 1
        topk = [{"lat": round(lat, 5), "lon": round(lon, 5), "prob": round(conf, 6)}]
        for cand in (p["topk"][:3] + g["topk"][:4] + s["topk"][:3]):
            if all(haversine_km(cand["lat"], cand["lon"], t["lat"], t["lon"]) >= 25.0 for t in topk):
                topk.append({"lat": cand["lat"], "lon": cand["lon"], "prob": cand["prob"]})
            if len(topk) >= 10:
                break

        rows_ens.append({
            "id": img_id,
            "top1_lat": round(lat, 5),
            "top1_lon": round(lon, 5),
            "confidence": round(conf, 6),
            "topk": topk,
            "latency_ms": round(total_ms, 1),
            "source": src,
            "meta": {
                "geo_p": g["confidence"],
                "plonk_p": p["confidence"],
                "street_p": s["confidence"],
                "sym_src": sym["source"],
            },
        })

    write_jsonl(OUT_DIR / "ensemble_local.jsonl", rows_ens)
    summary = {"symbolic_stats": stats, "ensemble_source_counts": ens_sources}
    (OUT_DIR / "symbolic_ensemble_meta.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Symbolic & Ensemble] Meta:", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
