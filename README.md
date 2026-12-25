# visual-geoloc-bench

Reproducible research benchmark for **blind Visual Geo-localization** (zero EXIF metadata), evaluating retrieval, generative flow matching, zero-shot street-level vision-language, symbolic OCR/geocoding, and VLM paradigms.

> 🔌 **Standalone Tool & Plugins (`dsh-geoloc`, Antigravity `geoloc-tool`, CLI & Web Workbench)** have been split into a dedicated repository:
> **[https://github.com/name115515/visual-geoloc-plugin](https://github.com/name115515/visual-geoloc-plugin)**
>
> This repository contains **only research/benchmark code and dataset manifests** (no raw images, no generated reports/charts, and no plugin packages).

---

## Repository Structure

### V1 Benchmark (`n = 40`: `2 Regions × 4 Tiers × 5`)
- `dataset/manifest.csv` — metadata & ground-truth WGS-84 coordinates for `Global_Hot` vs `CN_NonHot` (no images committed)
- `strip_exif.py` — strip EXIF/GPS metadata and rebuild clean RGB JPEGs
- `run_geoclip.py` — GeoCLIP blind inference (exports JSONL)
- `run_ocr_fallback.py` / `run_ocr_prior_fix.py` — OCR + geocoding fallback studies
- `run_vlm.py` — OpenAI-compatible VLM zero-shot / routed benchmark
- `run_calibration_study.py` — 25 km region aggregation & cross-validated temperature scaling
- `run_ablations_4b_4c.py` — degradation / gallery ablations
- `evaluate.py` — unified Haversine, Acc@R, Top-K recall, ECE, and attribution evaluator

### V2 Multi-Paradigm Benchmark (`n = 120`: `3 Regions × 4 Tiers × 10`)
- `dataset_v2/manifest_v2.csv` — expanded `Global_Hot` / `CN_Hot` / `CN_NonHot` × `T1..T4` manifest (no images committed)
- `research_v2/gazetteer/cities_gazetteer.json` — objective GeoNames `cities15000` city list (645 cities)
- `research_v2/build_dataset_v2.py` & `research_v2/refetch_weak_slots.py` — Wikimedia Commons CC collection & EXIF-free rebuild
- `research_v2/verify_models.py` — local GPU VRAM & latency sanity checks
- `research_v2/eval_suite.py` — unified metrics, Bootstrap 95% CI, McNemar & Wilcoxon tests, Risk-Coverage
- `research_v2/run_geoclip_v2.py` — GeoCLIP + cross-dataset calibration transfer
- `research_v2/run_plonk_v2.py` — `PLONK-YFCC` & `PLONK-OSV5M` flow matching inference
- `research_v2/run_streetclip_v2.py` — `StreetCLIP` flat & hierarchical zero-shot city matching
- `research_v2/run_symbolic_and_ensemble_v2.py` — symbolic OCR/CropZoom/Overpass & local ensemble (requires `visual-geoloc-plugin`)
- `research_v2/run_robustness_v2.py` — compression & blur degradation benchmark
- `research_v2/run_vlm_aligned_analysis.py` — aligned VLM & routing comparison
- `research_v2/run_all_eval.py` & `research_v2/make_figures.py` — summary table and figure generation

---

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install --no-cache-dir -r requirements.txt
# Optional for V2 PLONK scripts (avoiding scipy/numpy downgrade):
.venv/Scripts/python -m pip install --no-cache-dir --no-deps diff-plonk
# Optional for run_symbolic_and_ensemble_v2.py:
.venv/Scripts/python -m pip install --no-cache-dir "git+https://github.com/name115515/visual-geoloc-plugin.git"
```

---

## Running Benchmarks

### V1 (`n = 40`)
```bash
python strip_exif.py <raw_images_dir> dataset/images
python run_geoclip.py
python evaluate.py results/geoclip_raw.jsonl
```

### V2 (`n = 120`)
```bash
python research_v2/build_dataset_v2.py
python research_v2/verify_models.py
python research_v2/run_geoclip_v2.py
python research_v2/run_plonk_v2.py
python research_v2/run_streetclip_v2.py
python research_v2/run_symbolic_and_ensemble_v2.py   # requires visual-geoloc-plugin
python research_v2/run_all_eval.py
```

---

## Optional Environment Variables

| Variable | Purpose |
| --- | --- |
| `HF_HOME` / `TORCH_HOME` | Override Hugging Face & PyTorch hub model caches |
| `VLM_API_KEY` / `VLM_BASE_URL` / `VLM_MODEL` | OpenAI-compatible VLM endpoint for `run_vlm.py` (never hardcode keys) |
| `AMAP_API_KEY` | Optional Amap geocoding for Chinese place names |

---

## Privacy, Data Sources & License

- Code is licensed under the [MIT License](./LICENSE).
- Manifests reference public Wikimedia Commons images under their respective Creative Commons licenses; raw images are not redistributed here.
- Intended strictly for academic/reproducible research on open datasets and landmarks. **Do not** use for tracking individuals or locating private/non-public sites.
