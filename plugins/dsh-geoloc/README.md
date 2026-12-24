# dsh-geoloc

Standalone DeepSeek Harness (DSH) native Cordis plugin exposing **8 visual geo-localization tools** with an embedded `python/geoloc_tool` core and zero hardcoded paths.

## Online Install (Recommended)

Install directly from GitHub Release (no need to clone the repository):

```powershell
# Desktop profile
dsh plugin --profile desktop add https://github.com/name115515/visual-geoloc-bench/releases/download/v0.3.0/dsh-geoloc-0.3.0.tgz

# Headless CLI profile
dsh plugin --profile headless add https://github.com/name115515/visual-geoloc-bench/releases/download/v0.3.0/dsh-geoloc-0.3.0.tgz
```

### Alternative: Local Standalone Install

```powershell
# Desktop profile
dsh plugin --profile desktop add file:<path-to>/plugins/dsh-geoloc

# Headless CLI profile
dsh plugin --profile headless add file:<path-to>/plugins/dsh-geoloc
```

On first tool call, the plugin automatically resolves (or creates) a lightweight Python venv under `~/.dsh-geoloc/venv` with `Pillow`, `numpy`, and `requests`, and caches satellite tiles inside `~/.dsh-geoloc/cache`.

## Optional Config Override (`cordis.patch.yml`)

```yaml
- id: geoloc
  config:
    pythonPath: ""       # optional; set to reuse an existing GPU/GeoCLIP venv
    locatorRoot: ""      # optional; defaults to embedded ./python core
    dataDir: ""          # optional; defaults to ~/.dsh-geoloc
    defaultUseExif: true
    defaultMode: auto    # auto | local | vlm | hybrid
    enableL3: true
    promptGuidance: true
    promptOrder: 155
    toolTimeoutMs: 180000
```

## Optional Environment Variables

- `VLM_API_KEY`, `VLM_BASE_URL`, `VLM_MODEL`: unlocks `mode="vlm"` / `hybrid` / L3 verification without installing PyTorch.
- `GEOLOC_PYTHON`: explicitly override the Python interpreter.
- `AMAP_API_KEY`: enables Amap geocoding for Chinese queries (auto-converted from `GCJ-02 → WGS-84`).
- `MAPILLARY_ACCESS_TOKEN`: enables `geoloc_fetch_streetview`.

## Smoke Test

```powershell
node --check lib/runtime.js
node --check lib/bridge.js
node --check lib/index.js
node test/smoke.mjs
```
