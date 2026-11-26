# NeuroForge — Current Project Status

**Status:** Phases 0–11 Complete, Independently Audited & Accepted  
**Implementation:** Phases 1–11 complete, independently audited, and verified  
**Current gate:** Final Acceptance Audit complete (D-001 through D-028 satisfied)  
**Last verified commit:** `f0760a9` (plus Cloudflare Workers Static Assets + `/api/*` proxy, `Dockerfile`, `.dockerignore`, `render.yaml`, and README deployment updates)

## Post-Acceptance Hardening & UI Enhancement

- **Skills08 Global Installation (`C:\Users\athar\.gemini\config\skills`):** Installed missing Group A skills (`security-audit`, `humanizer`, `code-simplification`, `simplify-codebase`, `browser-testing-with-devtools`, `debugging-and-error-recovery`) plus `understand-anything` using isolated `.venv` without altering global Python; SHA-256 verified cleanly across installed packages.
- **Security Hardening (`security-audit`):**
  - Added strict HTTP response security headers & CSP (`script-src 'self'`, `style-src 'self'` with zero `'unsafe-inline'`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` on `/api/*`), `2 MiB` JSON body size cap (`413`), and tightened CORS headers (`Content-Type`, `Accept`).
  - Bounded background execution queue (`_MAX_PENDING_JOBS = 16`, HTTP `429`) and retained job history (`_MAX_RETAINED_JOBS = 100`), plus `max_length` schema caps (`1000` predict records, `4000` chars objective prompt), `model_name` identifier validation, `suite_dir` containment assertions, and symlink rejection on SPA static serving.
  - Added `validate_llm_base_url` (SSRF/cleartext guard allowing HTTPS or loopback HTTP only, blocking credentials/fragments/link-local IPs) and explicit `follow_redirects=False` on `OpenAICompatiblePlanner`.
  - Added `--allow-remote` safety gate to `neuroforge serve` when binding non-loopback hosts.
- **Workbench UI Redesign & Guided Onboarding (Scroll-Free Full-Screen Monochrome Cockpit):**
  - Replaced dark-mode cards, animated shader/particle backdrops, glowing borders, and decorative pills with a full-viewport `100dvh` desktop cockpit (`>= 1024px` × `540px` locked frame with small-screen fallback). Page UI chrome stays strictly monochrome (`#ffffff` / `#fafafa` / `#0a0a0a` / `#525252` / `#737373` / `#e5e5e5`), while SVG charts, runtime bars, probability cutoff bars, and chart legend swatches use solid semantic green (`#16a34a`), yellow (`#eab308`), and red (`#dc2626`) (`style-src 'self'` CSP clean, zero JSX `style={}` attributes).
  - Balanced layout rhythm across free vertical and horizontal space with `clamp(..., vh, ...)` proportions and eliminated window/table scrollbars via pinned `.pane-footer` bars, `TablePager` pagination (`Jobs` 3/pg, `Columns` 6/pg, `Candidates` 8/pg, `Threshold sweep` 8/pg, `Subgroup metrics` 5/pg, `Search steps` 8/pg, `Model registry` 7/pg, and `Batch scoring` 5/pg), a simultaneous dual-zone `1 Run` right column (`Jobs` + `Dataset health` / schema preview), a master-detail `2 Results` view, and a 4-lens switcher (`Curves`, `Thresholds & slices`, `Runtime`, `Search log`) in `3 Analysis`. Added overlapping `200ms/260ms` `cubic-bezier(0.16, 1, 0.3, 1)` `ViewTransition` crossfades, smooth `300ms` CSS Grid guide drawer accordions, animated SVG bars/Pareto hover states, and `@media (prefers-reduced-motion: reduce)` parity.
  - Upgraded user-facing outputs, onboarding, and run management: plain factual section labels without AI staging/em-dash filler, dismissible first-run sample launcher, two-tab `How it works` drawer (`Workflow guide` / `System guarantees`), structured candidate parameter & rule pills, readable rejection breakdowns, key-value planner step detail cards (no raw JSON dumps), a single-record probability-vs-cutoff SVG bar + margin verdict, batch summary stats with `Copy summary` / `Copy prediction JSON`, live elapsed timers (`RUNNING · Ns`), workspace CSV upload (`POST /api/datasets/upload`), auto-populated target/label dropdowns (`GET /api/datasets/schema`), and safe suite removal (`DELETE /api/suites/{suite_id}` + `TrackingDatabase.delete_suite` + inline-confirmed header `Delete` control).
  - **Verification:** `npm run build` (`tsc --noEmit && vite build`, 34 modules, `dist/assets/index-CDn_5jS3.js` + `dist/assets/index-rzyPKKuo.css`), zero JSX `style={` matches, monochrome UI chrome + solid semantic green/yellow/red SVG chart colors, `tests/integration/test_api.py` (`5 passed`), plus prior full backend/domain run (`ruff format --check .` on 97 files, `ruff check .`, `pytest -v` **`389 passed, 6 warnings in 102.92s`** with no subsequent Python edits), outside-`pytest` `TestClient(create_app())` `/api/health` check (`llm_configured: True`, `llm_model: 'nvidia/nemotron-3.5-bolt-e4b'`, zero secrets leaked), and live `neuroforge serve` HTTP `200 OK` session confirmation.
- **NVIDIA NIM & Local `.env` LLM Integration (`nvidia/nemotron-3.5-bolt-e4b`):**
  - Added `load_local_dotenv` in `neuroforge.agent` (allowlisting `NEUROFORGE_LLM_API_KEY`, `NEUROFORGE_LLM_BASE_URL`, and `NEUROFORGE_LLM_MODEL`, rejecting symlinks, and isolated from `pytest`), wired env resolution into `OpenAICompatiblePlanner` and `run_agentic_planning_loop`, exposed safe non-secret `llm_configured` and `llm_model` fields on `/api/health`, and added automatic + manual planner selection in `1 Run`.
  - Populated gitignored `.env` for NVIDIA NIM (`https://integrate.api.nvidia.com/v1`, `nvidia/nemotron-3.5-bolt-e4b`) and documented placeholder environment variables in `.env.example`.
- **Free Cloud Deployment (Cloudflare Workers Edge + Render Docker Blueprint):**
  - Added [`worker/index.js`](worker/index.js), [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore), and [`render.yaml`](render.yaml) (multi-stage Node 22 + Python 3.11 Docker image for Render Free + streaming `/api/*` Cloudflare Worker with edge CSP security headers and observability).
  - Deployed static frontend assets and Worker `neuroforge` cleanly to `https://neuroforge.atharvawani.workers.dev`.

## Current Vision

Build an evidence-grounded autonomous ML experimentation and engineering platform. Deterministic components execute, measure, validate, and select. AI agents propose experiments and explain verified evidence.

## Completed (Phases 0–11)

- **Phase 0 (`2ede8b2`):** Governance, specifications, architecture, hardware baseline (`D-001`–`D-020`), isolated `.venv` Python 3.11.15.
- **Phase 1 (`ff206d4`..`4d707c4`):** Core deterministic ML execution engine, leakage-safe preprocessing pipelines (`D-015`), stratified splitting (`D-012`, `D-019`), test protection (`D-017`), atomic JSON + SHA-256 verification (`D-018`).
- **Phase 2 (`c408355`):** Dataset intelligence profiler (`data/profiler.py`), cardinality/imbalance/leakage heuristics with explicit blind-spot disclosures.
- **Phase 3 (`e37111f`):** Local WAL SQLite tracking (`TrackingDatabase`), optional `mlflow-skinny` mirror (`D-022`), reproducible reconstruction (`reproduce`), `history`/`show` CLI.
- **Phase 4 (`faa66b0`):** Constrained Optuna TPE optimization (`D-023`) with allowlisted bounds (`SAFE_SEARCH_BOUNDS`) and full trial persistence.
- **Phase 5 (`9f4fd26`):** Validation-only probability calibration, ROC/PR curves, threshold tuning, permutation importances, aggregate subgroup slices, and observations vs hypotheses (`D-024`).
- **Phase 6 (`fa8f865`):** CPU latency/memory/size benchmarking (`psutil`, `tracemalloc`, `perf_counter_ns`), `joblib` zlib compression, and `skl2onnx` + `onnxruntime` verification with honest `UNSUPPORTED`/`REJECTED` gating (`D-025`).
- **Phase 7 (`bc1cdb8`):** Generalized operational constraint evaluation (`p95_inference_latency_ms`, `serialized_model_size_mb`, `peak_memory_mb`, `cold_start_ms`) and multi-objective Pareto frontier (`selection_report.json`).
- **Phase 8 (`4fb1158`):** Bounded LangGraph stateful planner (`D-026`), read-only validation tool sandbox, deterministic proposal validator, NL objective interpreter, zero-API heuristic planner, and optional OpenAI-compatible backend.
- **Phase 9 (`d30b4a2`):** Versioned local model registry (`STAGING`/`PRODUCTION`/`ARCHIVED`), constant-time SHA-256 pre-registration/pre-promotion checks, zero-retrain rollback, strict `FeatureFieldSpec` validation, unified `joblib`/`onnx_runtime` inference, and standalone `serve_predict.py` bundle export.
- **Phase 10 (`d72d002`):** Local FastAPI + OpenAPI service (`D-027`), single-worker bounded job queue, React + TypeScript + Vite 5-panel telemetry dashboard (`D-028`), and `neuroforge serve`.
- **Phase 11 (Verified):**
  - Equal-budget planner benchmark (`scripts/benchmark_planners.py`, `docs/benchmarks/planner_comparison.md`): Bounded agent converged in `6` runs (`25.900s`) vs Optuna HPO `9` runs (`45.816s`) vs Baseline `3` runs (`24.222s`), achieving `0.8980` held-out test F1 (`6.874 ms` p95 latency, `0.0049 MB`).
  - Portfolio `README.md`, `.env.example`, direct dependency completeness in `pyproject.toml`.
  - Clean-install verification in isolated temporary Python 3.11 `.venv` (`nf_clean_install_test` exited `0`).
  - Live HTTP + static React SPA end-to-end verification (`LIVE_HTTP_OK: 0.1.0`).
  - Independent `neuroforge_auditor` review executed; all discovered Major and Minor issues resolved (`tune_validation_threshold` validation-only constraint filtering, strict `.csv` + hidden-file rejection in API, `experiment_id` traversal guards, `README.md` / `planner_comparison.md` exactness fixes, frontend live-predict version binding & on-demand diagnostics/benchmark controls).
  - Independent acceptance audit (Stages 1–14) resolved `loky` multiprocessing deadlock/leak in `diagnostics._compute_feature_importances` (`joblib.parallel_config(backend="threading")`) and `_wait_for_job` timeout headroom in `tests/integration/test_api.py`, re-verified clean-install temp `.venv` (`run`/`register`/`predict`), live HTTP all-endpoints check, 2-run bitwise reproducibility (`0.0` metric delta), and equal-budget benchmark parity.
  - **Final Verification Evidence:** Complete test suite (`pytest -v`), `ruff format --check .`, `ruff check .`, and `npm run build` (`tsc --noEmit && vite build`) verified cleanly against the final repository state.
