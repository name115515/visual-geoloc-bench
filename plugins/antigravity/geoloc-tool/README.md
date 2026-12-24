# Visual GeoLoc Tool — Standalone Antigravity Plugin

Fully self-contained Antigravity plugin bundling:
- Embedded `python/geoloc_tool/` core (zero repo path dependency)
- Zero-dep Node launcher (`scripts/launcher.mjs`) that auto-bootstraps a lightweight venv inside `${PLUGIN_DATA}/venv` with `Pillow`, `numpy`, and `requests`
- 8 MCP tools (including `geoloc_runtime_status` for self-diagnostics)
- The `visual-geoloc` skill

## Standalone Install

Copy this folder **alone** to `%USERPROFILE%\.gemini\config\plugins\geoloc-tool\` (or `<workspace>\.agents\plugins\geoloc-tool\`), then manage/enable it at `[geoloc-tool](customization://geoloc-tool)`.

No manual path edits are required. On first run, the plugin automatically creates its managed venv inside `${PLUGIN_DATA}/venv` and stores downloaded satellite tiles/cache inside `${PLUGIN_DATA}/cache`.

## Optional Enhancements

- **Custom Python**: set `GEOLOC_PYTHON` to reuse an existing virtualenv (e.g., one with GPU PyTorch + GeoCLIP + RapidOCR).
- **Offline Local Vision (GeoCLIP + RapidOCR)**: run `geoloc_runtime_status` to get the exact one-line `pip install --no-cache-dir` command for the plugin's Python interpreter.
- **VLM Reasoning**: set `VLM_API_KEY`, `VLM_BASE_URL`, `VLM_MODEL` to unlock `mode="vlm"` / `hybrid` / L3 verification without installing PyTorch.
- **China Geocoding / Street View**: optionally set `AMAP_API_KEY` (auto `GCJ-02 → WGS-84`) and `MAPILLARY_ACCESS_TOKEN`.
