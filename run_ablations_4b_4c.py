import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf_cache"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from geoclip import GeoCLIP


def haversine_km_batch(lat1: float, lon1: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lats)
    dp = np.radians(lats - lat1)
    dl = np.radians(lons - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@torch.no_grad()
def encode_locations_batched(model: GeoCLIP, gps_tensor: torch.Tensor, batch_size: int = 16384) -> torch.Tensor:
    chunks = []
    for i in range(0, len(gps_tensor), batch_size):
        feats = model.location_encoder(gps_tensor[i : i + batch_size])
        chunks.append(F.normalize(feats, dim=1))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def run_experiment(
    model: GeoCLIP,
    images: list[Path],
    gallery_gps: torch.Tensor,
    gallery_feats: torch.Tensor,
    out_path: Path,
    model_tag: str,
    blur_radius: float = 0.0,
    device: str = "cuda",
):
    gallery_np = gallery_gps.cpu().numpy()
    gallery_lats, gallery_lons = gallery_np[:, 0], gallery_np[:, 1]
    logit_scale = model.logit_scale.exp().item()

    with open(out_path, "w", encoding="utf-8") as fout:
        for img_path in images:
            with Image.open(img_path) as raw:
                rgb = raw.convert("RGB")
                if blur_radius > 0:
                    rgb = rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                x = model.image_encoder.preprocess_image(rgb).to(device)

            img_feat = F.normalize(model.image_encoder(x), dim=1)
            logits = logit_scale * (img_feat @ gallery_feats.t())[0]
            probs = logits.softmax(dim=-1)

            top_p, top_idx = torch.topk(probs, k=10)
            top_p_np = top_p.cpu().numpy()
            top_idx_np = top_idx.cpu().numpy()
            top_logits_np = logits[top_idx].cpu().numpy()

            top1_lat = float(gallery_lats[top_idx_np[0]])
            top1_lon = float(gallery_lons[top_idx_np[0]])
            top1_prob = float(top_p_np[0])

            dists = haversine_km_batch(top1_lat, top1_lon, gallery_lats, gallery_lons)
            probs_np = probs.cpu().numpy()
            reg25 = float(probs_np[dists <= 25.0].sum())
            reg200 = float(probs_np[dists <= 200.0].sum())

            rec = {
                "id": img_path.stem,
                "filename": img_path.name,
                "model": model_tag,
                "top1_lat": round(top1_lat, 5),
                "top1_lon": round(top1_lon, 5),
                "top1_prob": round(top1_prob, 6),
                "top1_logit": round(float(top_logits_np[0]), 4),
                "region_prob_25km": round(reg25, 6),
                "region_prob_200km": round(reg200, 6),
                "pred_density_1km": int((dists <= 1.0).sum()),
                "pred_density_25km": int((dists <= 25.0).sum()),
                "logit_scale": round(logit_scale, 4),
                "top10": [
                    {
                        "lat": round(float(gallery_lats[i]), 5),
                        "lon": round(float(gallery_lons[i]), 5),
                        "prob": round(float(p), 6),
                    }
                    for i, p in zip(top_idx_np, top_p_np)
                ],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"完成 {model_tag} -> {out_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    model = GeoCLIP().to(device).eval()
    images = sorted(Path("dataset/images").glob("*.jpg"))

    base_gps = model.gps_gallery
    base_feats = encode_locations_batched(model, base_gps)

    print("\n[1/2] 运行实验 4B：高斯模糊消融 (radius=4)...")
    run_experiment(
        model, images, base_gps, base_feats,
        Path("results/geoclip_blur_raw.jsonl"),
        "geoclip-blur-r4", blur_radius=4.0, device=device,
    )

    print("\n[2/2] 运行实验 4C：扩充中国 0.25° 均匀网格候选库...")
    lats = np.arange(18.0, 54.01, 0.25, dtype=np.float32)
    lons = np.arange(73.0, 135.01, 0.25, dtype=np.float32)
    grid_lat, grid_lon = np.meshgrid(lats, lons, indexing="ij")
    cn_grid = np.stack([grid_lat.ravel(), grid_lon.ravel()], axis=1)
    print(f"  原候选点: {len(base_gps)} | 新增中国均匀网格点: {len(cn_grid)} | 总计: {len(base_gps) + len(cn_grid)}")

    cn_gps_tensor = torch.from_numpy(cn_grid).to(device)
    ext_gps = torch.cat([base_gps, cn_gps_tensor], dim=0)
    ext_feats = encode_locations_batched(model, ext_gps)

    run_experiment(
        model, images, ext_gps, ext_feats,
        Path("results/geoclip_cn_grid_raw.jsonl"),
        "geoclip-cn-grid-0.25deg", blur_radius=0.0, device=device,
    )


if __name__ == "__main__":
    main()
