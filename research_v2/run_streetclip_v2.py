"""步骤 4c：StreetCLIP 零样本城市定位（基于官方 GeoNames cities15000 零泄露地名库）。

严格零泄露：地名库完全来自公开 GeoNames 人口 >= 15,000 城市表，按人口客观选取，
绝不人工参照测试集增删城市。

同时输出两份对照结果：
    - results/study_v2/streetclip.jsonl       （直接全球+中国 ~800 城市零样本匹配）
    - results/study_v2/streetclip_hier.jsonl  （先国家/地区 -> 再城内精排的两级层次零样本）
    - results/study_v2/streetclip_meta.json   （耗时、VRAM、词表规模）
"""
import gc
import io
import json
import os
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch_cache"))
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from eval_suite import haversine_km

IMG_DIR = ROOT / "dataset_v2" / "images"
OUT_DIR = ROOT / "results" / "study_v2"
GAZ_DIR = ROOT / "research_v2" / "gazetteer"
GEONAMES_ZIP_URL = "https://download.geonames.org/export/dump/cities15000.zip"
COUNTRY_INFO_URL = "https://download.geonames.org/export/dump/countryInfo.txt"


def build_gazetteer(global_top: int = 650, china_top: int = 200) -> list[dict]:
    """从官方 GeoNames 构造客观、零泄露的全球+中国主要城市列表。"""
    GAZ_DIR.mkdir(parents=True, exist_ok=True)
    cache_json = GAZ_DIR / "cities_gazetteer.json"
    if cache_json.exists():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    print("[StreetCLIP] Downloading GeoNames cities15000 & countryInfo...")
    country_names = {}
    rc = requests.get(COUNTRY_INFO_URL, timeout=30)
    rc.raise_for_status()
    for line in rc.text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 5:
            country_names[parts[0]] = parts[4]

    rz = requests.get(GEONAMES_ZIP_URL, timeout=60)
    rz.raise_for_status()
    all_cities = []
    with zipfile.ZipFile(io.BytesIO(rz.content)) as zf:
        with zf.open("cities15000.txt") as f:
            for raw in f:
                parts = raw.decode("utf-8", errors="replace").rstrip("\n").split("\t")
                if len(parts) < 15:
                    continue
                name = parts[2] or parts[1]  # asciiname preferred
                lat = float(parts[4])
                lon = float(parts[5])
                cc = parts[8]
                pop = int(parts[14] or 0)
                if not name or pop <= 0:
                    continue
                all_cities.append({
                    "name": name,
                    "country_code": cc,
                    "country": country_names.get(cc, cc),
                    "lat": round(lat, 5),
                    "lon": round(lon, 5),
                    "pop": pop,
                })

    all_cities.sort(key=lambda c: -c["pop"])
    cn_codes = {"CN", "HK", "MO", "TW"}
    picked = []
    seen = set()

    def _add(city):
        key = (city["name"].lower(), city["country_code"])
        if key in seen:
            return
        seen.add(key)
        picked.append(city)

    for c in all_cities[:global_top]:
        _add(c)
    cn_added = 0
    for c in all_cities:
        if c["country_code"] in cn_codes:
            _add(c)
            cn_added += 1
            if cn_added >= china_top:
                break

    # 补充全球核心知名小城市/旅游点/自然国家公园（仅用 GeoNames 人口前 15 的国家首都保底）
    capital_added = 0
    cache_json.write_text(json.dumps(picked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[StreetCLIP] Built objective gazetteer: {len(picked)} cities ({sum(c['country_code'] in cn_codes for c in picked)} in Greater China)")
    return picked


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cities = build_gazetteer(global_top=650, china_top=220)
    countries = sorted({c["country"] for c in cities})
    country_to_idx = {c: i for i, c in enumerate(countries)}
    city_country_idx = np.array([country_to_idx[c["country"]] for c in cities], dtype=int)
    c_lats = np.array([c["lat"] for c in cities], dtype=np.float64)
    c_lons = np.array([c["lon"] for c in cities], dtype=np.float64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    model = CLIPModel.from_pretrained("geolocal/StreetCLIP").to(device).eval()

    # 预编码城市与国家文本向量（类似 GeoCLIP 预编码 10 万地点库）
    city_prompts = [f"A Street View photo in {c['name']}, {c['country']}" for c in cities]
    country_prompts = [f"A Street View photo in {ct}" for ct in countries]

    def encode_texts(prompts: list[str], bs: int = 128) -> torch.Tensor:
        chunks = []
        for i in range(0, len(prompts), bs):
            inp = proc(text=prompts[i : i + bs], return_tensors="pt", padding=True, truncation=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            feats = F.normalize(model.get_text_features(**inp), dim=1)
            chunks.append(feats)
        return torch.cat(chunks, dim=0)

    city_feats = encode_texts(city_prompts)
    country_feats = encode_texts(country_prompts)
    logit_scale = float(model.logit_scale.exp().item())
    load_s = time.perf_counter() - t_load0

    images = sorted(IMG_DIR.glob("*.jpg"))
    print(f"[StreetCLIP] device={device} | load={load_s:.2f}s | cities={len(cities)} | countries={len(countries)} | n={len(images)}")

    # Warmup
    with Image.open(images[0]) as im0:
        wi = proc(images=im0.convert("RGB"), return_tensors="pt")
        wi = {k: v.to(device) for k, v in wi.items()}
        _ = model.get_image_features(**wi)
    if device == "cuda":
        torch.cuda.synchronize()

    rows_flat, rows_hier = [], []
    latencies = []
    for idx, img_p in enumerate(images, start=1):
        t0 = time.perf_counter()
        with Image.open(img_p) as im:
            inp = proc(images=im.convert("RGB"), return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        img_feat = F.normalize(model.get_image_features(**inp), dim=1)

        # 1. Flat city probabilities
        city_logits = logit_scale * (img_feat @ city_feats.t())[0]
        city_probs = city_logits.softmax(dim=-1).cpu().numpy()

        # 2. Hierarchical: P(city | img) ∝ P(country | img) * P(city | country, img)
        country_logits = logit_scale * (img_feat @ country_feats.t())[0]
        country_probs = country_logits.softmax(dim=-1).cpu().numpy()
        hier_probs = city_probs * country_probs[city_country_idx]
        hier_probs = hier_probs / max(1e-12, hier_probs.sum())

        if device == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        for tag, probs, bucket in (("streetclip", city_probs, rows_flat), ("streetclip_hier", hier_probs, rows_hier)):
            order = np.argsort(-probs)[:10]
            t1_i = int(order[0])
            t1_lat, t1_lon = float(c_lats[t1_i]), float(c_lons[t1_i])
            ds = haversine_km(t1_lat, t1_lon, c_lats, c_lons)
            reg25 = float(probs[ds <= 25.0].sum())
            topk = [
                {
                    "lat": round(float(c_lats[i]), 5),
                    "lon": round(float(c_lons[i]), 5),
                    "prob": round(float(probs[i]), 6),
                    "place": f"{cities[i]['name']}, {cities[i]['country']}",
                }
                for i in order
            ]
            bucket.append({
                "id": img_p.stem,
                "top1_lat": round(t1_lat, 5),
                "top1_lon": round(t1_lon, 5),
                "confidence": round(reg25, 6),
                "confidence_raw": round(float(probs[t1_i]), 6),
                "topk": topk,
                "latency_ms": round(lat_ms, 2),
                "source": tag,
                "meta": {"place": f"{cities[t1_i]['name']}, {cities[t1_i]['country']}"},
            })

        if idx % 30 == 0 or idx == len(images):
            print(f"  [{idx:3d}/{len(images)}] {img_p.stem} | flat={rows_flat[-1]['meta']['place']} ({rows_flat[-1]['confidence']:.3f}) | {lat_ms:.1f}ms")

    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
    write_jsonl(OUT_DIR / "streetclip.jsonl", rows_flat)
    write_jsonl(OUT_DIR / "streetclip_hier.jsonl", rows_hier)
    meta = {
        "device": device,
        "load_s": round(load_s, 2),
        "peak_vram_mb": vram_mb,
        "gpu_median_ms": round(float(np.median(latencies)), 2),
        "n_cities": len(cities),
        "n_countries": len(countries),
    }
    (OUT_DIR / "streetclip_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[StreetCLIP] Done! Meta:", json.dumps(meta, indent=2))
    del model, city_feats, country_feats
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
