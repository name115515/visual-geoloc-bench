import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf_cache"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from geoclip import GeoCLIP


def haversine_km_batch(lat1: float, lon1: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    R = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lats)
    dp = np.radians(lats - lat1)
    dl = np.radians(lons - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@torch.no_grad()
def main():
    img_dir = Path("dataset/images")
    out_path = Path("results/geoclip_raw.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    model = GeoCLIP().to(device).eval()

    gallery_gps = model.gps_gallery

    gallery_feats = F.normalize(model.location_encoder(gallery_gps), dim=1)

    gallery_np = gallery_gps.cpu().numpy()
    gallery_lats, gallery_lons = gallery_np[:, 0], gallery_np[:, 1]

    logit_scale = model.logit_scale.exp().item()

    images = sorted(img_dir.glob("*.jpg"))
    print(f"开始推理，共 {len(images)} 张图片...")

    with open(out_path, "w", encoding="utf-8") as fout:
        for idx, img_path in enumerate(images, start=1):
            with Image.open(img_path) as raw:
                x = model.image_encoder.preprocess_image(raw.convert("RGB")).to(device)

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

            region_prob_25km = float(probs_np[dists <= 25.0].sum())
            region_prob_200km = float(probs_np[dists <= 200.0].sum())

            pred_density_1km = int((dists <= 1.0).sum())
            pred_density_25km = int((dists <= 25.0).sum())

            record = {
                "id": img_path.stem,
                "filename": img_path.name,
                "model": "geoclip-1.3.0",
                "top1_lat": round(top1_lat, 5),
                "top1_lon": round(top1_lon, 5),
                "top1_prob": round(top1_prob, 6),
                "top1_logit": round(float(top_logits_np[0]), 4),
                "region_prob_25km": round(region_prob_25km, 6),
                "region_prob_200km": round(region_prob_200km, 6),
                "pred_density_1km": pred_density_1km,
                "pred_density_25km": pred_density_25km,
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
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            if idx % 10 == 0 or idx == len(images):
                print(f"  进度: {idx}/{len(images)}")

    print(f"完成！原始预测已保存到: {out_path}")


if __name__ == "__main__":
    main()
