"""步骤 4b：PLONK（生成式黎曼流匹配定位）在 dataset_v2 (n=120) 上的盲测推理。

同时运行两个权重：
    - PLONK-YFCC   (DINOv2-L/14-reg + Riemannian Flow Matching on YFCC-100M)
    - PLONK-OSV5M  (StreetCLIP      + Riemannian Flow Matching on OpenStreetView-5M)

每张图采样 K=64 个球面粒子（固定种子 2026），通过球面 25 km 密度众数（KDE Mode）提取主预测点，
并以“落在主预测 25 km 半径内的粒子占比”作为原生生成式不确定度/置信度。
"""
import argparse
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
import torch
from PIL import Image
from plonk import PlonkPipeline

from eval_suite import haversine_km

IMG_DIR = ROOT / "dataset_v2" / "images"
OUT_DIR = ROOT / "results" / "study_v2"

MODEL_MAP = {
    "plonk_yfcc": "nicolas-dufour/PLONK_YFCC",
    "plonk_osv5m": "nicolas-dufour/PLONK_OSV_5M",
}


def spherical_centroid(lats: np.ndarray, lons: np.ndarray) -> tuple[float, float]:
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    mx, my, mz = float(x.mean()), float(y.mean()), float(z.mean())
    norm = max(1e-12, float(np.sqrt(mx * mx + my * my + mz * mz)))
    c_lat = float(np.degrees(np.arcsin(np.clip(mz / norm, -1.0, 1.0))))
    c_lon = float(np.degrees(np.arctan2(my, mx)))
    return c_lat, c_lon


def extract_kde_modes(coords: np.ndarray, radius_km: float = 25.0, min_sep_km: float = 25.0, max_k: int = 5):
    """从 K=64 个球面粒子中提取密度众数（Mode）与多峰 Top-K 候选。"""
    lats = coords[:, 0].astype(np.float64)
    lons = coords[:, 1].astype(np.float64)
    n = len(lats)

    # KxK 球面距离矩阵
    dmat = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :])
    counts = (dmat <= radius_km).sum(axis=1)
    # 破平局：邻居距离总和越小越靠前
    order = np.lexsort((dmat.mean(axis=1), -counts))

    used = np.zeros(n, dtype=bool)
    modes = []
    for idx in order:
        if used[idx]:
            continue
        in_cluster = dmat[idx] <= radius_km
        # 防止已选模态附近的点重复成簇
        c_lat, c_lon = spherical_centroid(lats[in_cluster], lons[in_cluster])
        if any(haversine_km(c_lat, c_lon, m["lat"], m["lon"]) < min_sep_km for m in modes):
            continue
        prob = float(in_cluster.sum() / n)
        modes.append({"lat": round(c_lat, 5), "lon": round(c_lon, 5), "prob": round(prob, 6)})
        used |= in_cluster
        if len(modes) >= max_k:
            break

    # 额外记录粒子离散度（到主众数的中位距离 km，可做不确定度参考）
    main_d = haversine_km(modes[0]["lat"], modes[0]["lon"], lats, lons)
    spread_med_km = float(np.median(main_d))
    spread_p90_km = float(np.quantile(main_d, 0.90))
    return modes, spread_med_km, spread_p90_km


def run_one(model_key: str, num_particles: int = 64, num_steps: int = 32):
    repo_id = MODEL_MAP[model_key]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{model_key}.jsonl"
    meta_path = OUT_DIR / f"{model_key}_meta.json"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    pipe = PlonkPipeline(repo_id, device=device)
    load_s = time.perf_counter() - t_load0

    images = sorted(IMG_DIR.glob("*.jpg"))
    print(f"[{model_key}] device={device} | load={load_s:.2f}s | K={num_particles} | steps={num_steps} | n={len(images)}")

    # 单独测一次 K=1 延迟做工程对比（先 warmup）
    with Image.open(images[0]) as im0:
        im0_rgb = im0.convert("RGB")
        _ = pipe([im0_rgb], batch_size=1, num_steps=num_steps, generator=torch.Generator(device=device).manual_seed(1))
    if device == "cuda":
        torch.cuda.synchronize()
    k1_ms_list = []
    for p in images[:10]:
        with Image.open(p) as im:
            im_rgb = im.convert("RGB")
        t0 = time.perf_counter()
        _ = pipe([im_rgb], batch_size=1, num_steps=num_steps, generator=torch.Generator(device=device).manual_seed(1))
        if device == "cuda":
            torch.cuda.synchronize()
        k1_ms_list.append((time.perf_counter() - t0) * 1000.0)

    # 正式跑全量 K=64 盲测（只提取 1 次特征并重复给流匹配采样器，避免重复跑 64 遍 ViT/DINOv2！）
    latencies = []
    with out_path.open("w", encoding="utf-8") as fout:
        for idx, img_p in enumerate(images, start=1):
            with Image.open(img_p) as im:
                im_rgb = im.convert("RGB")
            t0 = time.perf_counter()
            gen = torch.Generator(device=device).manual_seed(2026 + idx)
            coords_t = pipe([im_rgb], batch_size=num_particles, num_steps=num_steps, generator=gen)
            if device == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(lat_ms)

            coords = coords_t.detach().cpu().numpy() if hasattr(coords_t, "detach") else np.asarray(coords_t)
            modes, spread_med, spread_p90 = extract_kde_modes(coords, radius_km=25.0, min_sep_km=25.0, max_k=5)
            rec = {
                "id": img_p.stem,
                "top1_lat": modes[0]["lat"],
                "top1_lon": modes[0]["lon"],
                "confidence": modes[0]["prob"],
                "topk": modes,
                "latency_ms": round(lat_ms, 1),
                "source": model_key,
                "meta": {
                    "k": num_particles,
                    "steps": num_steps,
                    "spread_med_km": round(spread_med, 2),
                    "spread_p90_km": round(spread_p90, 2),
                },
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 20 == 0 or idx == len(images):
                print(
                    f"  [{idx:3d}/{len(images)}] {img_p.stem} | ({modes[0]['lat']:7.3f},{modes[0]['lon']:8.3f}) "
                    f"| p25={modes[0]['prob']:.3f} | spread={spread_med:.1f}km | {lat_ms:.0f}ms"
                )

    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
    meta = {
        "model_key": model_key,
        "repo_id": repo_id,
        "device": device,
        "load_s": round(load_s, 2),
        "peak_vram_mb": vram_mb,
        "k1_median_ms": round(float(np.median(k1_ms_list)), 1),
        "k64_median_ms": round(float(np.median(latencies)), 1),
        "k": num_particles,
        "steps": num_steps,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{model_key}] Done! Meta:", json.dumps(meta, indent=2))
    del pipe
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("plonk_yfcc", "plonk_osv5m", "both"), default="both")
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--steps", type=int, default=32)
    args = p.parse_args()
    keys = ["plonk_yfcc", "plonk_osv5m"] if args.model == "both" else [args.model]
    for k in keys:
        run_one(k, num_particles=args.k, num_steps=args.steps)


if __name__ == "__main__":
    main()
