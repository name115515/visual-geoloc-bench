# dsh-geoloc

Self-contained native DeepSeek Harness (DSH) Cordis plugin that exposes **8 visual geo-localization tools**. The package ships its complete Python MCP core, display metadata, and self-contained tests, so installing it does not require a repository checkout, an ambient virtual environment, or any machine-specific paths.

## Requirements

- DeepSeek Harness `^0.3.0-rc.3` (declared through `engines.dsh`)
- Node.js `>=22.0.0` (provided by DSH)
- Python `>=3.10` on `PATH` (3.11 or 3.12 recommended), or an existing environment configured through `pythonPath` / `GEOLOC_PYTHON`
- Network access to PyPI on first use, unless you provide a pre-provisioned Python environment

The managed environment installs only the core dependencies (`Pillow`, `numpy`, `requests`). GeoCLIP, RapidOCR, and CUDA are optional add-ons and are not downloaded automatically.

## Install

### From a GitHub Release

After the `v0.4.0` release artifact is published:

```powershell
# Desktop profile
dsh plugin --profile desktop add https://github.com/name115515/visual-geoloc-bench/releases/download/v0.4.0/dsh-geoloc-0.4.0.tgz

# Headless CLI profile
dsh plugin --profile headless add https://github.com/name115515/visual-geoloc-bench/releases/download/v0.4.0/dsh-geoloc-0.4.0.tgz
```

> The existing `v0.3.0` release is an earlier build. Use it only if you specifically need that version; it still contains the repository-local venv fallback and the external smoke-test fixture that `v0.4.0` removes.

### From a local tarball (recommended before the release is published)

Build the artifact from the plugin directory and install that single file; the installed plugin does not need the source tree to stay in place:

```powershell
cd plugins/dsh-geoloc
npm pack --pack-destination ../../dist
dsh plugin --profile desktop add file:<absolute-path>/dist/dsh-geoloc-0.4.0.tgz
```

Use `headless` instead of `desktop` for a headless CLI profile.

### From a local directory

```powershell
dsh plugin --profile desktop add file:<absolute-path>/plugins/dsh-geoloc
```

After installation, confirm that `dsh-geoloc` appears under **Plugins** (or with `dsh --profile desktop --dump-config`). A Desktop profile may need a new session before the updated tool schemas are visible.

## First run and data layout

The first tool call lazily resolves the embedded Python core and, when no explicit interpreter is configured, creates a managed virtual environment under the plugin data directory:

```text
~/.dsh-geoloc/
  venv/                 managed Python environment (core dependencies only)
  cache/                satellite tiles and other map artifacts
  hf_cache/             optional Hugging Face model cache
```

No command runs until a geo-localization tool is invoked. If `GEOLOC_DATA_DIR` or `dataDir` is set, the managed venv and caches live there instead. The plugin does not read a parent checkout or reuse a repository `.venv`.

The 8 exposed tools are:

- `geoloc_runtime_status` — engines, API-key booleans, managed Python and cache paths
- `geoloc_exif_inspect` — L0 EXIF/GPS inspection
- `geoloc_geoclip_locate` — calibrated local GeoCLIP retrieval
- `geoloc_ocr_extract` — local RapidOCR text extraction
- `geoloc_geocode_place` — Photon/Amap place lookup with coordinate conversion
- `geoloc_fetch_satellite` — Esri satellite mosaic
- `geoloc_fetch_streetview` — optional Mapillary street-level photo
- `geoloc_locate_image` — full four-stage location report

## Configuration

Override the plugin row in the profile's `cordis.patch.yml`:

```yaml
- id: geoloc
  config:
    pythonPath: ""       # optional existing Python; must already import Pillow, numpy, requests
    locatorRoot: ""      # optional core directory containing geoloc_tool/mcp_server.py
    dataDir: ""          # optional data dir; supports ~ and relative paths (default ~/.dsh-geoloc)
    defaultUseExif: true
    defaultMode: auto    # auto | local | vlm | hybrid
    enableL3: true
    promptGuidance: true
    promptOrder: 155
    toolTimeoutMs: 180000
```

`pythonPath` and `GEOLOC_PYTHON` are validated instead of silently ignored. A non-existent interpreter, a Python older than 3.10, or an interpreter missing the core packages produces an actionable error and names the setting to fix. If `locatorRoot` is set, it must contain `geoloc_tool/mcp_server.py`. Leave both empty for the fully self-contained default.

## Optional environment variables

- `GEOLOC_PYTHON` — explicit Python interpreter; same validation as `pythonPath`
- `GEOLOC_DATA_DIR` — default for the data directory when `dataDir` is empty
- `VLM_API_KEY`, `VLM_BASE_URL`, `VLM_MODEL` — enable OpenAI-compatible VLM features without installing PyTorch
- `AMAP_API_KEY` — enables Amap geocoding for Chinese queries (converted from GCJ-02 to WGS-84)
- `MAPILLARY_ACCESS_TOKEN` — enables `geoloc_fetch_streetview`
- `HF_HOME` — overrides the Hugging Face cache location

Secrets are read from the environment only. `geoloc_runtime_status` reports booleans, never secret values.

## Standalone behavior and failure handling

- The embedded `python/geoloc_tool` core is the only default; packaged and path resolution are anchored to the installed plugin directory.
- A missing embedded core fails immediately with a reinstall hint instead of searching parent directories.
- Managed-bootstrap progress goes to stderr; failures include the tail of the failing `venv` or `pip` output.
- A cross-process lock under the data directory prevents concurrent first calls from creating the same venv at once.
- The MCP stdio bridge handles startup failures, unexpected exits, aborted calls, timeouts, and broken pipes without leaving the host process with an unhandled stream error.
- A tool error is returned to the caller while the Python MCP server stays alive for later calls.

## Verification

From the plugin directory:

```powershell
node --check lib/runtime.js
node --check lib/bridge.js
node --check lib/index.js
node test/runtime.test.mjs
node test/smoke.mjs
npm pack --dry-run
```

`test/runtime.test.mjs` is network-free. `test/smoke.mjs` generates its own no-EXIF PNG in a unique temporary directory, bootstraps a fresh managed venv by default, starts the real embedded MCP server through `PythonMcpBridge`, and exercises status, EXIF inspection, tool errors, and cancellation. The first smoke run needs Python 3.10+ and PyPI access; set `GEOLOC_PYTHON` to a provisioned interpreter or `GEOLOC_TEST_DATA_DIR` to reuse a data directory for repeat runs.

## Privacy

Use this plugin only for research, open datasets, landmarks, and authorized photos. Do not use it to expose private residences or non-public addresses. The plugin sends satellite, geocoding, VLM, or street-view requests to their respective third-party services only when you invoke the corresponding tool.

## License

MIT. See [LICENSE](./LICENSE).
