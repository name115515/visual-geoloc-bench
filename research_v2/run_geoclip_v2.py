"""步骤 4a：GeoCLIP 在 dataset_v2 (n=120) 上的盲测推理与校准迁移研究。

输出：
    - results/study_v2/geoclip_raw_top1.jsonl      （原始单点 Softmax 概率）
    - results/study_v2/geoclip_reg25_t1.jsonl      （25 km 区域聚合概率 T=1.0）
    - results/study_v2/geoclip_cal_v1ts.jsonl      （直接迁移 v1 温度 T=1.4293）
    - results/study_v2/geoclip_cal.jsonl           （v2 5 折分层 CV 温度缩放）
    - results/study_v2/geoclip_meta.json           （GPU/CPU 延迟、显存、CV 温度）
"""
import gc
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch_cache"))
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from geoclip import GeoCLIP

from eval_suite import haversine_km

IMG_DIR = ROOT / "dataset_v2" / "images"
MANIFEST = ROOT / "dataset_v2" / "manifest_v2.csv"
OUT_DIR = ROOT / "results" / "study_v2"
V1_TEMP = 1.4293


def greedy_dedup_topk(order_idx, g_lats, g_lons, probs_cal, radius_km=25.0, min_sep_km=25.0, k=10):
    picked = []
    for idx in order_idx:
        i = int(idx)
        lat, lon = float(g_lats[i]), float(g_lons[i])
        if any(haversine_km(lat, lon, p["lat"], p["lon"]) < min_sep_km for p in picked):
            continue
        ds = haversine_km(lat, lon, g_lats, g_lons)
        cprob = float(probs_cal[ds <= radius_km].sum())
        picked.append({"lat": round(lat, 5), "lon": round(lon, 5), "prob": round(cprob, 6)})
        if len(picked) >= k:
            break
    return picked


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    model = GeoCLIP().to(device).eval()
    g_gps = model.gps_gallery
    chunks = []
    for i in range(0, len(g_gps), 16384):
        chunks.append(F.normalize(model.location_encoder(g_gps[i : i + 16384]), dim=1))
    g_feats = torch.cat(chunks, dim=0)
    g_np = g_gps.cpu().numpy()
    g_lats, g_lons = g_np[:, 0], g_np[:, 1]
    logit_scale = float(model.logit_scale.exp().item())
    load_s = time.perf_counter() - t_load0

    images = sorted(IMG_DIR.glob("*.jpg"))
    print(f"[GeoCLIP] device={device} | load={load_s:.2f}s | images={len(images)}")

    # 预存每张图的 Top-1 25km mask 逻辑用于快速重算任意温度 T 的区域概率
    # 为严谨做 CV 温度缩放，这里缓存 (logits_top_all) 为 fp16/cpu 向量，120 x 100000 x 2B = 24 MB，极轻！
    all_logits = []
    top1_masks = []
    meta_rows = []
    rows_raw, rows_t1, rows_v1ts = [], [], []

    # Warmup 1 image
    with Image.open(images[0]) as im0:
        wx = model.image_encoder.preprocess_image(im0.convert("RGB")).to(device)
        _ = model.image_encoder(wx)
    if device == "cuda":
        torch.cuda.synchronize()

    for idx, img_p in enumerate(images, start=1):
        t0 = time.perf_counter()
        with Image.open(img_p) as im:
            x = model.image_encoder.preprocess_image(im.convert("RGB")).to(device)
        feat = F.normalize(model.image_encoder(x), dim=1)
        logits = (logit_scale * (feat @ g_feats.t())[0])
        if device == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        logits_np = logits.cpu().numpy().astype(np.float32)
        all_logits.append(logits_np)

        order = np.argsort(-logits_np)[:2000]
        t1_i = int(order[0])
        t1_lat, t1_lon = float(g_lats[t1_i]), float(g_lons[t1_i])

        # 计算各温度下的概率
        l_shift = logits_np - logits_np.max()
        p_t1 = np.exp(l_shift)
        p_t1 /= p_t1.sum()

        lv = logits_np / V1_TEMP
        lv -= lv.max()
        p_v1 = np.exp(lv)
        p_v1 /= p_v1.sum()

        dists = haversine_km(t1_lat, t1_lon, g_lats, g_lons)
        mask25 = dists <= 25.0
        top1_masks.append(mask25)

        prob_raw = float(p_t1[t1_i])
        prob_reg25_t1 = float(p_t1[mask25].sum())
        prob_reg25_v1 = float(p_v1[mask25].sum())
        d1_cnt = int((dists <= 1.0).sum())
        d25_cnt = int(mask25.sum())

        topk_raw = [{"lat": round(float(g_lats[i]), 5), "lon": round(float(g_lons[i]), 5), "prob": round(float(p_t1[i]), 6)} for i in order[:10]]
        topk_dedup = greedy_dedup_topk(order, g_lats, g_lons, p_v1, 25.0, 25.0, 10)

        rows_raw.append({
            "id": img_p.stem, "top1_lat": round(t1_lat, 5), "top1_lon": round(t1_lon, 5),
            "confidence": round(prob_raw, 6), "topk": topk_raw, "latency_ms": round(lat_ms, 2),
            "source": "geoclip_raw", "meta": {"d1": d1_cnt, "d25": d25_cnt},
        })
        rows_t1.append({
            "id": img_p.stem, "top1_lat": round(t1_lat, 5), "top1_lon": round(t1_lon, 5),
            "confidence": round(prob_reg25_t1, 6), "confidence_raw": round(prob_raw, 6),
            "topk": topk_dedup, "latency_ms": round(lat_ms, 2),
            "source": "geoclip_reg25_t1", "meta": {"d1": d1_cnt, "d25": d25_cnt},
        })
        rows_v1ts.append({
            "id": img_p.stem, "top1_lat": round(t1_lat, 5), "top1_lon": round(t1_lon, 5),
            "confidence": round(prob_reg25_v1, 6), "confidence_raw": round(prob_raw, 6),
            "topk": topk_dedup, "latency_ms": round(lat_ms, 2),
            "source": "geoclip_cal_v1ts", "meta": {"T": V1_TEMP, "d1": d1_cnt, "d25": d25_cnt},
        })
        meta_rows.append({"id": img_p.stem, "t1_lat": t1_lat, "t1_lon": t1_lon, "lat_ms": lat_ms})
        if idx % 30 == 0 or idx == len(images):
            print(f"  [{idx:3d}/{len(images)}] last={lat_ms:.1f}ms | reg25_v1={prob_reg25_v1:.3f}")

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0

    # ---- v2 上 5 折分层 CV 拟合温度 T（仅在评测拟合环节使用 manifest，推理本身严格零泄露） ----
    manifest = pd.read_csv(MANIFEST).set_index("id")
    y_hit = np.array([
        int(haversine_km(manifest.loc[m["id"], "true_lat"], manifest.loc[m["id"], "true_lon"], m["t1_lat"], m["t1_lon"]) <= 25.0)
        for m in meta_rows
    ])
    strata = np.array([f"{manifest.loc[m['id'], 'region']}_{manifest.loc[m['id'], 'tier']}" for m in meta_rows])

    # 按分层随机分 5 折（固定种子 2026）
    rng = np.random.default_rng(2026)
    fold_ids = np.zeros(len(meta_rows), dtype=int)
    for st in np.unique(strata):
        idxs = np.where(strata == st)[0]
        rng.shuffle(idxs)
        for k, ii in enumerate(idxs):
            fold_ids[ii] = k % 5

    t_grid = np.geomspace(0.2, 8.0, 65)
    # 预计算所有样本在 t_grid 上的 reg25 概率（向量化）
    prob_grid = np.zeros((len(t_grid), len(meta_rows)), dtype=np.float32)
    for i in range(len(meta_rows)):
        lg = all_logits[i]
        mk = top1_masks[i]
        for ti, T in enumerate(t_grid):
            z = lg / T
            z -= z.max()
            ez = np.exp(z)
            prob_grid[ti, i] = float(ez[mk].sum() / ez.sum())

    oof_probs = np.zeros(len(meta_rows), dtype=np.float32)
    t_folds = []
    for f in range(5):
        tr = fold_ids != f
        va = fold_ids == f
        p_tr = np.clip(prob_grid[:, tr], 1e-6, 1.0 - 1e-6)
        y_tr = y_hit[tr][None, :]
        nlls = -np.mean(y_tr * np.log(p_tr) + (1.0 - y_tr) * np.log(1.0 - p_tr), axis=1)
        best_ti = int(np.argmin(nlls))
        t_folds.append(round(float(t_grid[best_ti]), 4))
        oof_probs[va] = prob_grid[best_ti, va]

    rows_cv = []
    for i, base in enumerate(rows_v1ts):
        r = dict(base)
        r["confidence"] = round(float(oof_probs[i]), 6)
        r["source"] = "geoclip_cal_v2cv"
        r["meta"] = {**base["meta"], "T_fold": t_folds[fold_ids[i]], "T_v2_mean": round(float(np.mean(t_folds)), 4)}
        rows_cv.append(r)

    write_jsonl(OUT_DIR / "geoclip_raw_top1.jsonl", rows_raw)
    write_jsonl(OUT_DIR / "geoclip_reg25_t1.jsonl", rows_t1)
    write_jsonl(OUT_DIR / "geoclip_cal_v1ts.jsonl", rows_v1ts)
    write_jsonl(OUT_DIR / "geoclip_cal.jsonl", rows_cv)

    # 释放 GPU 后做 10 张图 CPU 延迟抽测
    del model, g_feats, g_gps
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    cpu_ms = []
    print("[GeoCLIP] Benchmarking CPU latency (10 images)...")
    model_cpu = GeoCLIP().to("cpu").eval()
    g_cpu = F.normalize(model_cpu.location_encoder(model_cpu.gps_gallery), dim=1)
    with Image.open(images[0]) as im0:
        _ = model_cpu.image_encoder(model_cpu.image_encoder.preprocess_image(im0.convert("RGB")))
    for img_p in images[:10]:
        t0 = time.perf_counter()
        with Image.open(img_p) as im:
            xc = model_cpu.image_encoder.preprocess_image(im.convert("RGB"))
        fc = F.normalize(model_cpu.image_encoder(xc), dim=1)
        _ = (fc @ g_cpu.t())[0]
        cpu_ms.append((time.perf_counter() - t0) * 1000.0)

    meta = {
        "device": device,
        "load_s": round(load_s, 2),
        "peak_vram_mb": peak_vram_mb,
        "gpu_median_ms": round(float(np.median([m["lat_ms"] for m in meta_rows])), 2),
        "cpu_median_ms": round(float(np.median(cpu_ms)), 1),
        "v1_temp": V1_TEMP,
        "v2_cv_temps": t_folds,
        "v2_cv_temp_mean": round(float(np.mean(t_folds)), 4),
        "logit_scale": round(logit_scale, 4),
    }
    (OUT_DIR / "geoclip_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[GeoCLIP] Meta:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
