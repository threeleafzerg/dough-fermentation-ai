# `dough-fermentation-ai` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete, reproducible `dough-fermentation-ai` GitHub repository for a 4-week winter break Shanghai high school 综评 project, including structured CSV templates, deterministic Physics-Informed Ridge AI pipeline (`model_weights.json`), publication charts, 6 Markdown guides/paper/defense templates, a 14-slide PowerPoint deck, and an interactive `index.html` portal with a live browser predictor.

**Architecture:** All filenames are strictly English. The AI core (`src/train_model.py`, `src/predict.py`) implements exact closed-form `StandardScaler + Ridge(alpha)` with `LeaveOneGroupOut` cross-validation by experiment day in pure NumPy/Pandas (mathematically identical to scikit-learn's `Pipeline([StandardScaler(), Ridge])` with zero heavy dependency barrier) and serializes all learned weights, scalers, and baseline rules into `models/model_weights.json`. Both `src/predict.py` and the zero-backend `index.html` web portal read `models/model_weights.json` using the exact same inference equation.

**Tech Stack:** Python 3.10+ (`numpy`, `pandas`, `matplotlib`, `python-pptx`, `pytest`), Vanilla HTML5/CSS3/ES6 (zero external CDN dependencies, GitHub Pages ready).

**Commit Identity Rule:** For every commit in `/home/scratch.zhouhaiy_sw/workspace/LLM-code-repo/dough-fermentation-ai`, pass `-c user.name="threeleafzerg" -c user.email="threeleafzerg@users.noreply.github.com"` without modifying global `~/.gitconfig`.

---

## File Structure Map

| File Path | Single Responsibility |
|---|---|
| `.gitignore` | Exclude Python caches, virtualenvs, OS metadata, temporary artifacts |
| `requirements.txt` | Pin minimal Python dependencies (`numpy`, `pandas`, `matplotlib`, `python-pptx`, `pytest`) |
| `data/experiment_records.csv` | Empty 21-row formal winter-break recording table (2 pilot + 12 train + 6 test + 1 home) |
| `data/photo_heights_template.csv` | Single-batch 5-point height reading log template (`t=0..120` min at 2-min steps) |
| `data/demo_sample_data.csv` | Clearly labeled synthetic 18-batch demo dataset for pre-winter-break pipeline testing |
| `src/train_model.py` | Load CSV, run day-grouped LOGO CV for Ridge $\alpha \in \{0.1, 1.0, 10.0\}$, fit A/B/C/D, write `models/model_weights.json` |
| `src/predict.py` | Load `models/model_weights.json`, predict remaining & total time for all 4 methods + feature contributions |
| `tests/test_pipeline.py` | Pytest suite covering feature extraction, LOGO CV zero-leakage, Ridge math, determinism, validity guards, and CLI parity |
| `src/generate_charts.py` | Render 4 publication-grade PNG charts into `assets/charts/` |
| `docs/01_procurement_list.md` | One-shot pre-winter-break shopping list (~620–825 RMB), search keywords, acceptance checks |
| `docs/02_experiment_protocol.md` | 4-week (12 days × 2 hours) SOP, Day-1 pilot lock rule, troubleshooting |
| `docs/03_experiment_summary.md` | Structured winter-break results & Day-12 mantou validation summary template |
| `docs/04_ai_methodology.md` | Physics features, 4-method benchmark, closed-form Ridge math, weight interpretability |
| `docs/05_research_paper_template.md` | Formal Shanghai high school 综评 research report template (3500–5000 words structure) |
| `docs/06_defense_slides_outline.md` | 14-slide defense script, timing guide, and high-frequency examiner Q&A |
| `presentation/build_defense_deck.py` | Reproducible `python-pptx` script generating `presentation/defense_deck.pptx` |
| `presentation/defense_deck.pptx` | 14-slide 16:9 defense deck embedding charts and clear photo placeholders |
| `assets/photos/README.md` | Naming conventions & privacy guidelines for winter-break experimental photos |
| `index.html` | Responsive 6-section project guide portal + live 4-method JS fermentation predictor |
| `README.md` | GitHub repository homepage, quickstart, reproducibility commands, file navigation |

---

### Task 1: Repository Scaffolding & Structured CSV Data Templates

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `assets/photos/README.md`
- Create: `data/experiment_records.csv`
- Create: `data/photo_heights_template.csv`
- Create: `data/demo_sample_data.csv`

- [ ] **Step 1: Create `.gitignore`, `requirements.txt`, and `assets/photos/README.md`**
  - `.gitignore` ignores `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.venv/`, `.DS_Store`, `*.tmp`.
  - `requirements.txt` lists `numpy>=1.24`, `pandas>=2.0`, `matplotlib>=3.7`, `python-pptx>=0.6.23`, `pytest>=7.0`.
  - `assets/photos/README.md` documents photo folder convention (`assets/photos/DEV26_01/DEV26_01_t020.jpg`) and privacy rules (no faces, addresses, or school identifiers).

- [ ] **Step 2: Create `data/experiment_records.csv` and `data/photo_heights_template.csv`**
  - `data/experiment_records.csv` columns:
    `batch_id,experiment_day_id,split,target_temp_c,date,container_id,flour_g,water_g,yeast_g,sample_dough_g,initial_dough_temp_c,T_avg_early,H0_mm,H_mid_mm,H_early_mm,R_mid,R_early,slope_early,T_target_min,status,notes`
  - Pre-populate the 21 planned rows (`PILOT30_01`, `PILOT34_01`, `DEV26_01..04`, `DEV30_01..04`, `DEV34_01..04`, `TEST26_01..02`, `TEST30_01..02`, `TEST34_01..02`, `HOME_01`) with measurement columns blank.
  - `data/photo_heights_template.csv` columns:
    `batch_id,photo_file,clock_time,elapsed_min,air_temp_c,h1_mm,h2_mm,h3_mm,h4_mm,h5_mm,h_mean_mm,height_ratio_R,notes` with `elapsed_min` from `0` to `120` in steps of `2`.

- [ ] **Step 3: Create `data/demo_sample_data.csv`**
  - 18 synthetic rows (12 `train` across 6 days `DEV-D01..DEV-D06` + 6 `test` across 3 days `TEST-D01..TEST-D03`) at 26/30/34℃ following realistic yeast fermentation kinetics (faster at 34℃ ~52–58 min, moderate at 30℃ ~70–78 min, slower at 26℃ ~92–104 min, with realistic batch-to-batch yeast-vigor variation captured by `R_early` and `slope_early`), with every row's `notes` explicitly stating `SYNTHETIC_DEMO_ONLY`.

- [ ] **Step 4: Verify CSV parsing**
  - Run: `python3 -c "import pandas as pd; df=pd.read_csv('data/demo_sample_data.csv'); assert len(df)==18 and (df['split']=='train').sum()==12 and (df['split']=='test').sum()==6; rec=pd.read_csv('data/experiment_records.csv'); assert len(rec)==21; print('CSVs OK')"`
  - Expected: `CSVs OK`

- [ ] **Step 5: Commit Task 1**
  - `git add .gitignore requirements.txt assets/photos/README.md data/ && git -c user.name="threeleafzerg" -c user.email="threeleafzerg@users.noreply.github.com" commit -m "chore: scaffold repo config and structured CSV templates"`

---

### Task 2: Physics-Informed Ridge Training & Prediction Pipeline (TDD)

**Files:**
- Create: `tests/test_pipeline.py`
- Create: `src/train_model.py`
- Create: `src/predict.py`
- Output: `models/model_weights.json`

- [ ] **Step 1: Write failing tests in `tests/test_pipeline.py`**
  - Test `compute_features_from_heights`: verifies `R_mid = H_mid / H0`, `R_early = H_early / H0`, `slope_early = (R_early - R_mid) / (window - mid)`.
  - Test `fit_ridge_closed_form`: verifies exact closed-form Ridge math matches `(Z^T Z + alpha * I)^-1 Z^T (y - y_mean)` and zero-leakage standardization.
  - Test `run_logo_cv`: verifies day-grouped `LeaveOneGroupOut` holds out both batches of the same `experiment_day_id` together (never splits same day across train/val).
  - Test `train_and_export`: verifies `models/model_weights.json` contains all required schema keys (`model_version`, `is_demo_weights`, `scaler_mean`, `scaler_scale`, `weights`, `bias`, `alpha`, `baselines`, `evaluation_summary`), produces negative weights for `T_avg_early`, `R_early`, `slope_early` on demo data, and is 100% deterministic across two runs.
  - Test `predict_all_methods`: verifies Methods A, B, C, D predictions, per-feature contributions `w_i * z_i` sum with `bias` to `remaining_min`, and validity guards (e.g., `slope <= 0` or `H_early - H_mid < 2.0` flags Method C invalid; out-of-range temperature emits warning).

- [ ] **Step 2: Run pytest to verify failure before implementation**
  - Run: `pytest tests/test_pipeline.py -v`
  - Expected: `ModuleNotFoundError` / `ImportError`

- [ ] **Step 3: Implement `src/train_model.py`**
  - Functions:
    - `load_and_prepare_dataset(csv_path, mid_minutes=10, window_minutes=20)`: parses CSV, auto-computes `R_mid`, `R_early`, `slope_early` from `H0_mm`, `H_mid_mm`, `H_early_mm` if blank, drops rows with missing `T_target_min` or `status != "ok"` with explicit count logging.
    - `fit_standard_ridge(X, y, alpha)`: returns `(scaler_mean, scaler_scale, weights, bias)` via exact `np.linalg.solve(Z.T @ Z + alpha * np.eye(d), Z.T @ (y - y_mean))`.
    - `predict_ridge_raw(X, mean, scale, weights, bias)`: returns remaining minutes `bias + ((X - mean) / scale) @ weights`.
    - `logo_cv_mae(df_train, feature_cols, alpha, window_minutes)`: groups by `experiment_day_id`, computes out-of-fold MAE strictly fitting scaler & Ridge inside each training fold.
    - `evaluate_four_methods(df_train, df_test, model_artifact)`: computes predictions, validity flags, MAE, signed bias, max error, and valid counts for A (Fixed Median), B (Temp Lookup), C (Linear Extrapolation with `H_early - H_mid >= 2.0 mm` & `s > 0` check), and D (Ridge with `[0, 240]` guard).
    - CLI entrypoint (`--data`, `--out`, `--version`, `--demo` flag or auto-detect `SYNTHETIC_DEMO_ONLY`, `--mid-min`, `--window-min`).

- [ ] **Step 4: Implement `src/predict.py`**
  - Functions:
    - `load_weights(path)`
    - `predict_single(weights_dict, T_avg_early, H0_mm, H_mid_mm, H_early_mm, current_elapsed_min=None)`: returns dictionary with computed `R_mid`, `R_early`, `slope_early`, predictions from A/B/C/D (total time & remaining time from `current_elapsed_min` if delayed), per-feature minute contributions, validity flags, fallback suggestions, and temperature range warnings.
    - CLI entrypoint: `python3 src/predict.py --weights models/model_weights.json --temp 30.0 --h0 32.0 --h-mid 33.8 --h-early 36.8 [--elapsed 22]`

- [ ] **Step 5: Run pytest and execute pipeline on `data/demo_sample_data.csv`**
  - Run: `pytest tests/test_pipeline.py -v`
  - Run: `python3 src/train_model.py --data data/demo_sample_data.csv --out models/model_weights.json --version v0.1-demo-synthetic`
  - Run: `python3 src/predict.py --weights models/model_weights.json --temp 30.0 --h0 32.0 --h-mid 33.8 --h-early 36.8`
  - Expected: All pytest tests PASS; `models/model_weights.json` created with `is_demo_weights: true`.

- [ ] **Step 6: Commit Task 2**
  - `git add src/train_model.py src/predict.py tests/test_pipeline.py models/model_weights.json && git -c user.name="threeleafzerg" -c user.email="threeleafzerg@users.noreply.github.com" commit -m "feat: add physics-informed Ridge training, CLI predictor, and tests"`

---

### Task 3: Publication-Grade Chart Generator (`src/generate_charts.py`)

**Files:**
- Create: `src/generate_charts.py`
- Output: `assets/charts/method_mae_comparison.png`
- Output: `assets/charts/prediction_parity.png`
- Output: `assets/charts/ridge_weights.png`
- Output: `assets/charts/temp_vs_fermentation_time.png`

- [ ] **Step 1: Implement `src/generate_charts.py`**
  - Auto-selects clean font (`Noto Sans CJK JP` / `DejaVu Sans`) and applies consistent warm-navy & wheat-gold academic palette (`#1B365D`, `#D97706`, `#2A9D8F`, `#64748B`).
  - Watermarks charts with `DEMO SYNTHETIC DATA` subtitle automatically whenever `weights["is_demo_weights"]` is `true` (and removes watermark automatically once real winter-break data is trained!).
  - Generates 4 high-DPI (200 DPI) charts:
    1. `temp_vs_fermentation_time.png`: Scatter + group median bars of $T_{1.8}$ vs. early ambient temperature across 26/30/34℃ (train vs. test).
    2. `method_mae_comparison.png`: Bar chart comparing holdout test MAE across Methods A, B, C, D with exact value labels.
    3. `prediction_parity.png`: Predicted vs. Actual $T_{1.8}$ parity plot with $y=x$ reference line and $\pm 5\text{ min}$ band for B, C, D on holdout test batches.
    4. `ridge_weights.png`: Horizontal bar chart of standardized Ridge weights (`T_avg_early`, `R_early`, `slope_early`) showing direction and magnitude of physical influence.

- [ ] **Step 2: Run chart generator and verify output PNGs exist and are non-empty**
  - Run: `python3 src/generate_charts.py --data data/demo_sample_data.csv --weights models/model_weights.json --out-dir assets/charts`
  - Run: `ls -lh assets/charts/*.png`
  - Expected: 4 PNG files, each > 20 KB.

- [ ] **Step 3: Commit Task 3**
  - `git add src/generate_charts.py assets/charts/ && git -c user.name="threeleafzerg" -c user.email="threeleafzerg@users.noreply.github.com" commit -m "feat: add automated chart generator and demo plots"`

---

### Task 4: Complete Project Documentation Suite (6 English-Named Docs + `README.md`)

**Files:**
- Create: `docs/01_procurement_list.md`
- Create: `docs/02_experiment_protocol.md`
- Create: `docs/03_experiment_summary.md`
- Create: `docs/04_ai_methodology.md`
- Create: `docs/05_research_paper_template.md`
- Create: `docs/06_defense_slides_outline.md`
- Create: `README.md`

- [ ] **Step 1: Write `docs/01_procurement_list.md` and `docs/02_experiment_protocol.md`**
  - `01_procurement_list.md`: Complete one-shot pre-winter-break shopping table (specs, pitfall checks, Taobao/JD search keywords, budget ~620–825 RMB, home-reused items, arrival inspection checklist).
  - `02_experiment_protocol.md`: 4-week 12-day × 2-hour schedule, exact recipe, Day-1 pilot lock rule (20 min vs. 16 min), 2-hour dual-cup SOP, 5-point height reading & linear interpolation formula, anomaly & food-safety rules.

- [ ] **Step 2: Write `docs/03_experiment_summary.md` and `docs/04_ai_methodology.md`**
  - `03_experiment_summary.md`: Structured winter-break experiment logbook summary, 12+6 error summary tables, Day-12 real mantou steaming validation checklist, chart embeds.
  - `04_ai_methodology.md`: Causal boundary (why future data is forbidden), 4-method definitions, closed-form Ridge equation, `LeaveOneGroupOut` day-grouping rationale, JSON weight schema & physical interpretation guide, exact CLI reproduction commands.

- [ ] **Step 3: Write `docs/05_research_paper_template.md`, `docs/06_defense_slides_outline.md`, and `README.md`**
  - `05_research_paper_template.md`: Shanghai high school 综评 formal report template (Title, Abstract, Problem Framing, Literature Review citing 2003/2020/2025 DOIs, Methods, Results, Real Mantou Validation, Error Analysis & Limitations, References).
  - `06_defense_slides_outline.md`: 14-slide presentation outline (5–8 min pacing), talking points per slide, and 8 high-frequency Shanghai 综评 examiner Q&As with crisp model answers.
  - `README.md`: GitHub homepage with badges/description, 1-minute overview, quickstart commands, English directory tree, GitHub Pages link instructions.

- [ ] **Step 4: Commit Task 4**
  - `git add docs/0*.md README.md && git -c user.name="threeleafzerg" -c user.email="threeleafzerg@users.noreply.github.com" commit -m "docs: add 4-week procurement, SOP, AI guide, paper template, and defense outline"`

---

### Task 5: Reproducible 14-Slide Shanghai 综评 Defense PPT

**Files:**
- Create: `presentation/build_defense_deck.py`
- Output: `presentation/defense_deck.pptx`

- [ ] **Step 1: Implement `presentation/build_defense_deck.py`**
  - Uses `python-pptx` to generate a clean 16:9 widescreen (`13.333" × 7.5"`) 14-slide deck with warm-navy (`#1B365D`), wheat-gold (`#D97706`), slate (`#334155`), and warm off-white (`#F8FAFC`) styling.
  - Embeds the 4 charts from `assets/charts/` on Slides 8, 10, and 11, adds clean structured photo placeholder frames for winter-break apparatus/mantou photos on Slides 6 and 12, and populates speaker notes on every slide.

- [ ] **Step 2: Generate and verify `presentation/defense_deck.pptx`**
  - Run: `python3 presentation/build_defense_deck.py`
  - Run: `python3 -c "from pptx import Presentation; prs=Presentation('presentation/defense_deck.pptx'); assert len(prs.slides)==14; print('PPT slides:', len(prs.slides))"`
  - Expected: `PPT slides: 14`

- [ ] **Step 3: Commit Task 5**
  - `git add presentation/build_defense_deck.py presentation/defense_deck.pptx && git -c user.name="threeleafzerg" -c user.email="threeleafzerg@users.noreply.github.com" commit -m "feat: add reproducible 14-slide defense presentation generator and deck"`

---

### Task 6: Interactive Guide Portal & Live Browser Predictor (`index.html`)

**Files:**
- Create: `index.html`

- [ ] **Step 1: Build `index.html`**
  - Zero external CDN dependencies; clean responsive layout with sticky top nav and smooth section anchors.
  - **6 Sections**, each with concise executive summary + direct links to all repository files:
    1. Getting Started (4-week overview + roadmap cards)
    2. Materials & Procurement (summary table + pitfalls + link to `docs/01_procurement_list.md`)
    3. 4-Week Experiment Protocol (12-day compact grid + 2-hour SOP highlights + link to `docs/02_experiment_protocol.md`)
    4. Data & Results Summary (12+6 structure + chart previews from `assets/charts/` + links to `docs/03_experiment_summary.md` & CSVs)
    5. AI Application & **Live Fermentation Time Predictor**:
       - Fetches `models/model_weights.json` dynamically (with synced inline fallback object for offline `file://` opening).
       - Prominent status pill showing `DEMO WEIGHTS (Pre-Break Simulation)` vs `REAL EXPERIMENTAL WEIGHTS`.
       - Interactive inputs: Ambient Temperature `T_avg` (℃), Initial Height `H0` (mm), Mid Height `H_mid` (mm), Early Height `H_early` (mm), and Current Elapsed Time (min, handles reading delay).
       - Auto-computes `R_early` and `slope_early`, runs exact same formula as `src/predict.py` for Methods A, B, C, D, displays remaining minutes + suggested check time, shows horizontal feature-contribution bars ($w_i \cdot z_i$ in minutes), and alerts on out-of-range temperature or invalid slope.
    6. Research Paper & Defense PPT (综评 report outline, defense tips, links to `docs/05_research_paper_template.md`, `docs/06_defense_slides_outline.md`, `presentation/defense_deck.pptx`).

- [ ] **Step 2: Verify HTML links and Python-vs-JS numerical parity**
  - Run a Python verification script checking:
    1. Every local `href="..."` and `src="..."` in `index.html` exists on disk.
    2. Embedded fallback weights in `index.html` match `models/model_weights.json`.
    3. Zero non-ASCII filenames exist anywhere in the repo.

- [ ] **Step 3: Commit Task 6**
  - `git add index.html && git -c user.name="threeleafzerg" -c user.email="threeleafzerg@users.noreply.github.com" commit -m "feat: add interactive index.html project portal and live predictor"`

---

### Task 7: End-to-End Verification & Final Readiness Check

- [ ] **Step 1: Run full verification suite**
  - `pytest tests/test_pipeline.py -v`
  - Re-run `train_model.py` into `/tmp/verify_weights.json` and diff against `models/model_weights.json` (confirm byte-identical determinism).
  - Verify `git status` is clean, `git log --oneline` shows clean `threeleafzerg` authorship, and zero secrets/passwords exist anywhere in git history.
