# visual-geoloc-bench

Minimal reproducible benchmark scripts for visual geo-localization experiments (GeoCLIP, OCR + Photon geocoding, OpenAI-compatible VLM API, confidence calibration, and ablation studies).

## Structure

- `strip_exif.py` — Strip EXIF/GPS metadata from images by re-encoding pure RGB pixels.
- `dataset/manifest.csv` — Metadata table for the 40-image Wikimedia Commons CC benchmark (`id, region, tier, true_lat, true_lon, license, source_url`). Images are not committed; place EXIF-free files in `dataset/images/`.
- `run_geoclip.py` — Blind GeoCLIP inference saving predictions, Top-10 candidates, and 25 km / 200 km region-aggregated probabilities to `results/geoclip_raw.jsonl`.
- `evaluate.py` — Decoupled evaluator computing Haversine distance, median/P90 error, `Acc@25/200/750`, Oracle gallery coverage attribution, 5-bin ECE, and diagnostic plots.
- `run_ocr_fallback.py` — RapidOCR + unconstrained Photon geocoding fallback triggered when `region_prob_25km < 0.80`.
- `run_ocr_prior_fix.py` — Spatially constrained variant passing GeoCLIP Top-1 location bias (`location_bias_scale=0.5`) and a 2000 km sanity gate to Photon.
- `run_vlm.py` — Concurrent OpenAI-compatible VLM benchmark with per-model resumable caching, retry, and confidence-routed output (`region_prob_25km >= 0.80` fast path).
- `run_ablations_4b_4c.py` — Gaussian blur ablation (`radius=4`) and uniform China rectangular grid expansion (`+36,105` points).
- `run_calibration_study.py` — Aggregation radius sensitivity (`1..200 km`) and 5-fold stratified CV temperature scaling study.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Prepare EXIF-free images in `dataset/images/` matching `filename` in `dataset/manifest.csv`:

```bash
python strip_exif.py <raw_images_dir> dataset/images
```

## Usage

```bash
python run_geoclip.py
python evaluate.py results/geoclip_raw.jsonl

python run_ocr_fallback.py
python evaluate.py results/ocr_geoclip_raw.jsonl

python run_ocr_prior_fix.py
python evaluate.py results/ocr_prior_geoclip_raw.jsonl

python run_ablations_4b_4c.py
python run_calibration_study.py
```

For `run_vlm.py`, provide credentials via environment variables only:

```powershell
$env:VLM_API_KEY  = "<your_api_key>"
$env:VLM_BASE_URL = "https://api.openai.com/v1"
$env:VLM_MODEL    = "<vision_model_name>"
$env:VLM_WORKERS  = "4"

python run_vlm.py
```

## License & Ethics

Source images referenced in `dataset/manifest.csv` carry their respective Creative Commons licenses on Wikimedia Commons. Use only for research, educational benchmarking, and authorized image analysis.
