"""步骤 1：验证 4 大开源视觉定位模型在 RTX 5060 (8 GB) 上的加载、推理速度与峰值显存。

严格设置缓存目录到仓库内（.hf_cache / .torch_cache），避免写 C 盘权限错误。
逐个加载 -> 测完立即释放显存，防止 8 GB 显存 OOM。
"""
import gc
import inspect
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

OUT_PATH = ROOT / "results" / "study_v2" / "model_verify.json"
TEST_IMG = ROOT / "dataset" / "images" / "img_030.jpg"  # Big Ben, London (51.5007, -0.1246)


def reset_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = Image.open(TEST_IMG).convert("RGB")
    report = {"device": device, "test_image": str(TEST_IMG), "models": {}}

    # 1. GeoCLIP
    print("\n[1/4] Verifying GeoCLIP...")
    reset_cuda()
    try:
        import torch.nn.functional as F
        from geoclip import GeoCLIP

        t0 = time.perf_counter()
        m = GeoCLIP().to(device).eval()
        with torch.no_grad():
            g = F.normalize(m.location_encoder(m.gps_gallery), dim=1)
        load_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        with torch.no_grad():
            x = m.image_encoder.preprocess_image(img).to(device)
            feat = F.normalize(m.image_encoder(x), dim=1)
            logits = m.logit_scale.exp() * (feat @ g.t())[0]
            top_idx = int(torch.argmax(logits).item())
            lat, lon = float(m.gps_gallery[top_idx, 0]), float(m.gps_gallery[top_idx, 1])
        if device == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t1) * 1000.0
        vram = peak_vram_mb()
        report["models"]["geoclip"] = {
            "ok": True,
            "load_s": round(load_s, 2),
            "infer_ms": round(infer_ms, 1),
            "peak_vram_mb": vram,
            "sample_pred": [round(lat, 4), round(lon, 4)],
        }
        print(f"  OK | load={load_s:.2f}s | infer={infer_ms:.1f}ms | vram={vram}MB | pred=({lat:.4f}, {lon:.4f})")
        del m, g, x, feat, logits
    except Exception as e:
        report["models"]["geoclip"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        print(f"  FAIL | {type(e).__name__}: {e}")
    reset_cuda()

    # 2. Check PlonkPipeline signature
    try:
        from plonk import PlonkPipeline

        report["plonk_init_sig"] = str(inspect.signature(PlonkPipeline.__init__))
        report["plonk_call_sig"] = str(inspect.signature(PlonkPipeline.__call__))
        print(f"\n[PLONK] __init__{report['plonk_init_sig']}")
        print(f"[PLONK] __call__{report['plonk_call_sig']}")
    except Exception as e:
        report["plonk_import_error"] = f"{type(e).__name__}: {e}"
        print(f"\n[PLONK] import failed: {type(e).__name__}: {e}")

    # 3. PLONK-YFCC & PLONK-OSV5M
    for idx, (key, repo_id) in enumerate(
        [("plonk_yfcc", "nicolas-dufour/PLONK_YFCC"), ("plonk_osv5m", "nicolas-dufour/PLONK_OSV_5M")],
        start=2,
    ):
        print(f"\n[{idx}/4] Verifying {key} ({repo_id})...")
        reset_cuda()
        try:
            from plonk import PlonkPipeline

            t0 = time.perf_counter()
            pipe = PlonkPipeline(repo_id, device=device)
            load_s = time.perf_counter() - t0

            # Warmup / K=1
            gen = torch.Generator(device=device).manual_seed(2026)
            t1 = time.perf_counter()
            coords1 = pipe([img], batch_size=1, num_steps=32, generator=gen)
            if device == "cuda":
                torch.cuda.synchronize()
            ms_k1 = (time.perf_counter() - t1) * 1000.0
            c1 = (coords1.detach().cpu().numpy() if hasattr(coords1, "detach") else np.asarray(coords1))[0]

            # K=64 particles (pass single image so ViT/DINOv2 runs ONCE!)
            gen64 = torch.Generator(device=device).manual_seed(2026)
            t2 = time.perf_counter()
            coords64 = pipe([img], batch_size=64, num_steps=32, generator=gen64)
            if device == "cuda":
                torch.cuda.synchronize()
            ms_k64 = (time.perf_counter() - t2) * 1000.0
            c64 = coords64.detach().cpu().numpy() if hasattr(coords64, "detach") else np.asarray(coords64)

            vram = peak_vram_mb()
            report["models"][key] = {
                "ok": True,
                "repo_id": repo_id,
                "load_s": round(load_s, 2),
                "infer_k1_ms": round(ms_k1, 1),
                "infer_k64_ms": round(ms_k64, 1),
                "peak_vram_mb": vram,
                "sample_k1": [round(float(c1[0]), 4), round(float(c1[1]), 4)],
                "sample_k64_shape": list(c64.shape),
                "sample_k64_med": [round(float(np.median(c64[:, 0])), 4), round(float(np.median(c64[:, 1])), 4)],
            }
            print(
                f"  OK | load={load_s:.2f}s | K1={ms_k1:.1f}ms | K64={ms_k64:.1f}ms | vram={vram}MB | "
                f"k1=({c1[0]:.4f}, {c1[1]:.4f}) | med64=({np.median(c64[:,0]):.4f}, {np.median(c64[:,1]):.4f})"
            )
            del pipe, coords1, coords64
        except Exception as e:
            report["models"][key] = {"ok": False, "repo_id": repo_id, "error": f"{type(e).__name__}: {e}"}
            print(f"  FAIL | {type(e).__name__}: {e}")
        reset_cuda()

    # 4. StreetCLIP
    print("\n[4/4] Verifying StreetCLIP (geolocal/StreetCLIP)...")
    reset_cuda()
    try:
        from transformers import CLIPModel, CLIPProcessor

        t0 = time.perf_counter()
        proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
        model = CLIPModel.from_pretrained("geolocal/StreetCLIP").to(device).eval()
        load_s = time.perf_counter() - t0

        labels = ["London, United Kingdom", "Paris, France", "Tokyo, Japan", "Beijing, China", "New York, USA"]
        prompts = [f"A Street View photo in {l}" for l in labels]
        t1 = time.perf_counter()
        inputs = proc(text=prompts, images=img, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            probs = model(**inputs).logits_per_image.softmax(dim=1)[0].cpu().numpy()
        if device == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t1) * 1000.0
        vram = peak_vram_mb()
        best_i = int(np.argmax(probs))
        report["models"]["streetclip"] = {
            "ok": True,
            "load_s": round(load_s, 2),
            "infer_ms": round(infer_ms, 1),
            "peak_vram_mb": vram,
            "sample_pred": labels[best_i],
            "sample_prob": round(float(probs[best_i]), 4),
        }
        print(f"  OK | load={load_s:.2f}s | infer={infer_ms:.1f}ms | vram={vram}MB | pred={labels[best_i]} ({probs[best_i]:.3f})")
        del model, proc, inputs
    except Exception as e:
        report["models"]["streetclip"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        print(f"  FAIL | {type(e).__name__}: {e}")
    reset_cuda()

    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved verification report -> {OUT_PATH}")


if __name__ == "__main__":
    main()
