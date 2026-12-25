"""步骤 6a：实战画质退化鲁棒性消融（Clean vs 微信式压缩 vs 高斯模糊，分层抽取 n=48）。"""
import gc
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch_cache"))
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from geoclip import GeoCLIP
from plonk import PlonkPipeline
from transformers import CLIPModel, CLIPProcessor

from eval_suite import haversine_km
from run_plonk_v2 import extract_kde_modes

MANIFEST = ROOT / "dataset_v2" / "manifest_v2.csv"
IMG_DIR = ROOT / "dataset_v2" / "images"
GAZ_PATH = ROOT / "research_v2" / "gazetteer" / "cities_gazetteer.json"
OUT_DIR = ROOT / "results" / "study_v2"


def degrade_image(img: Image.Image, mode: str) -> Image.Image:
    im = img.convert("RGB").copy()
    if mode == "clean":
        return im
    if mode == "compressed":
        # 模拟社交软件转发压缩：最长边缩到 480px + JPEG quality=55
        im.thumbnail((480, 480), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=55)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if mode == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=3.0))
    raise ValueError(mode)


def pick_stratified_subset(df: pd.DataFrame, per_cell: int = 4, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for reg in ("Global_Hot", "CN_Hot", "CN_NonHot"):
        for tier in ("T1", "T2", "T3", "T4"):
            sub = df[(df["region"] == reg) & (df["tier"] == tier)].copy()
            idxs = rng.choice(len(sub), size=min(per_cell, len(sub)), replace=False)
            parts.append(sub.iloc[idxs])
    return pd.concat(parts, ignore_index=True)


def summarize(errs: list[float]) -> dict:
    a = np.asarray(errs, dtype=float)
    return {
        "n": len(errs),
        "median_km": round(float(np.median(a)), 2),
        "acc_25": round(float((a <= 25.0).mean() * 100), 1),
        "acc_200": round(float((a <= 200.0).mean() * 100), 1),
    }


def main():
    df = pd.read_csv(MANIFEST)
    sub = pick_stratified_subset(df, per_cell=4, seed=2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Robustness] Stratified n={len(sub)} | device={device}")

    truth = [(float(r.true_lat), float(r.true_lon)) for r in sub.itertuples()]
    imgs_by_mode = {"clean": [], "compressed": [], "blur": []}
    for r in sub.itertuples():
        with Image.open(IMG_DIR / r.filename) as raw:
            base = raw.convert("RGB")
            for mode in ("clean", "compressed", "blur"):
                imgs_by_mode[mode].append(degrade_image(base, mode))

    report = {"n": len(sub), "models": {}}

    # 1. GeoCLIP
    print("[Robustness] 1/4 GeoCLIP...")
    gc.collect()
    torch.cuda.empty_cache()
    gm = GeoCLIP().to(device).eval()
    with torch.no_grad():
        gg = gm.gps_gallery
        gf = torch.cat([F.normalize(gm.location_encoder(gg[i : i + 16384]), dim=1) for i in range(0, len(gg), 16384)], dim=0)
        gnp = gg.cpu().numpy()
        res_g = {}
        for mode in ("clean", "compressed", "blur"):
            errs = []
            for im, (tlat, tlon) in zip(imgs_by_mode[mode], truth):
                x = gm.image_encoder.preprocess_image(im).to(device)
                f = F.normalize(gm.image_encoder(x), dim=1)
                idx = int(torch.argmax(f @ gf.t()).item())
                errs.append(haversine_km(tlat, tlon, float(gnp[idx, 0]), float(gnp[idx, 1])))
            res_g[mode] = summarize(errs)
            print(f"  geoclip {mode:10s}: {res_g[mode]}")
    report["models"]["geoclip"] = res_g
    del gm, gf
    gc.collect()
    torch.cuda.empty_cache()

    # 2 & 3. PLONK-YFCC & PLONK-OSV5M (K=32 particles for fast robustness check)
    for key, repo in [("plonk_yfcc", "nicolas-dufour/PLONK_YFCC"), ("plonk_osv5m", "nicolas-dufour/PLONK_OSV_5M")]:
        print(f"[Robustness] {key}...")
        pipe = PlonkPipeline(repo, device=device)
        res_p = {}
        for mode in ("clean", "compressed", "blur"):
            errs = []
            for idx, (im, (tlat, tlon)) in enumerate(zip(imgs_by_mode[mode], truth)):
                gen = torch.Generator(device=device).manual_seed(777 + idx)
                raw_c = pipe([im], batch_size=32, num_steps=32, generator=gen)
                c = raw_c.detach().cpu().numpy() if hasattr(raw_c, "detach") else np.asarray(raw_c)
                modes, _, _ = extract_kde_modes(c, radius_km=25.0, max_k=1)
                errs.append(haversine_km(tlat, tlon, modes[0]["lat"], modes[0]["lon"]))
            res_p[mode] = summarize(errs)
            print(f"  {key:11s} {mode:10s}: {res_p[mode]}")
        report["models"][key] = res_p
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    # 4. StreetCLIP
    print("[Robustness] 4/4 StreetCLIP...")
    cities = json.loads(GAZ_PATH.read_text(encoding="utf-8"))
    proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
    sm = CLIPModel.from_pretrained("geolocal/StreetCLIP").to(device).eval()
    prompts = [f"A Street View photo in {c['name']}, {c['country']}" for c in cities]
    with torch.no_grad():
        tf = torch.cat([
            F.normalize(sm.get_text_features(**{k: v.to(device) for k, v in proc(text=prompts[i : i + 128], return_tensors="pt", padding=True, truncation=True).items()}), dim=1)
            for i in range(0, len(prompts), 128)
        ], dim=0)
        res_s = {}
        for mode in ("clean", "compressed", "blur"):
            errs = []
            for im, (tlat, tlon) in zip(imgs_by_mode[mode], truth):
                inp = {k: v.to(device) for k, v in proc(images=im, return_tensors="pt").items()}
                imf = F.normalize(sm.get_image_features(**inp), dim=1)
                bi = int(torch.argmax(imf @ tf.t()).item())
                errs.append(haversine_km(tlat, tlon, cities[bi]["lat"], cities[bi]["lon"]))
            res_s[mode] = summarize(errs)
            print(f"  streetclip {mode:10s}: {res_s[mode]}")
    report["models"]["streetclip"] = res_s
    del sm, tf
    gc.collect()
    torch.cuda.empty_cache()

    out_p = OUT_DIR / "robustness_v2.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved robustness results -> {out_p}")


if __name__ == "__main__":
    main()
