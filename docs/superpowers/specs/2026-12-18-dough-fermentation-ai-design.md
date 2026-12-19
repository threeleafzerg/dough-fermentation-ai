# Design Specification: `dough-fermentation-ai` (4-Week Winter Break Edition)

- **Date**: 2026-12-18
- **Repository**: `dough-fermentation-ai` (`https://github.com/threeleafzerg/dough-fermentation-ai.git`)
- **Local Path**: `/home/scratch.zhouhaiy_sw/workspace/LLM-code-repo/dough-fermentation-ai`
- **Target Use Case**: Shanghai High School Comprehensive Quality Evaluation (上海高中综合素质评价) parent-child winter break research project
- **Constraints**:
  - Total schedule: **4 weeks × 3 days/week × ~2 hours/day = 12 sessions (~24 hours total)**
  - Every experiment day strictly fits within **2 hours** from dough mixing to cleanup
  - **All filenames in the repository must be English-only**
  - **Privacy**: Public repository; exclude personal faces, school/home addresses, and corporate emails from commits and photos

---

## 1. Project Goals & Scope Compression

This project refactors the original 18-week, 34–38 batch high-school protocol (`Project03_Home_Dough_Experiment_Guide.md`) into a tight, scientifically rigorous 4-week winter break study: **predicting the remaining first-fermentation time of unsweetened white mantou (白馒头) dough using ambient temperature and early expansion observations**.

### What Is Cut (vs. Original 18-Week Protocol)
- Family interview questionnaires (3–5 households)
- Two-stage procurement and separate container-sample ordering
- 24℃ ultra-slow fermentation group (2.5–3.5+ hours, exceeds 2-hour daily cap)
- 10% double-blind photo re-reading by an independent annotator
- Separate 4 home big-dough trials + 4 dual-steamer blind contrast trials (total 16–20 redundant mixes removed)

### What Is Preserved for Scientific & 综评 Rigor
- Single controlled recipe (zero confounding ingredient variants)
- Strict independent batches (every batch starts from fresh weighing and kneading)
- Zero data leakage: predictions use only early observations ($t \le t_{\text{pred}}$); model hyperparameter selection uses `LeaveOneGroupOut` grouped by experiment day
- True holdout evaluation: 6 independent test batches collected on 3 brand-new days *after* locking model weights
- Honest 4-method benchmark (AI is evaluated against simple baselines without assuming AI must win)
- One end-to-end real-world mantou steaming validation on Day 12

---

## 2. Compressed 4-Week Experimental Design (12+6 Rigorous Plan)

### 2.1 Controlled Parameters
| Parameter | Fixed Specification |
|---|---|
| Flour | Jinshahe Household Wheat Flour (金沙河家用小麦粉, medium-protein, plain wheat flour only), **100.0 g** per batch, same lot number |
| Water | Bottled purified water (single brand), **55.0 g** (55% hydration), warmed to target initial dough temp **26 ± 2℃** |
| Yeast | Angel standard active dry yeast (安琪普通高活性干酵母, low-sugar/plain, 5 g sachets, same lot), **1.00 g** (1% baker's percentage), open a fresh sachet each experiment day |
| Additives | 0 g sugar, 0 g salt, 0 g oil, 0 g baking powder |
| Observed sample | **100.0 g** dough weighed into a 400–500 mL straight-walled transparent square container |
| Temperature levels | **26℃, 30℃, 34℃** (all reach endpoint in ~45–100 min, fitting strictly inside 2 hours) |
| Target endpoint | Mean 5-point height ratio $R(t) = H(t)/H_0 = 1.80$; actual endpoint time $T_{1.8}$ linearly interpolated between the adjacent 2-minute photos straddling 1.80: $T_{1.8} = t_1 + \frac{1.80 - R_1}{R_2 - R_1}(t_2 - t_1)$ |
| Photo & temp sampling | Auto photo every **2 minutes**; ambient air temperature logger every **1 minute** |
| Early prediction window | Default: **$t_{\text{mid}} = 10$ min, $t_{\text{pred}} = 20$ min**. **Day-1 Pilot Lock Rule**: if the 34℃ pilot reaches $R = 1.80$ in under 45 minutes, switch globally before Day 2 to **$t_{\text{mid}} = 8$ min, $t_{\text{pred}} = 16$ min** (both exact multiples of the 2-minute photo interval) and keep locked for all 18 formal batches |

### 2.2 Single-Session 2-Hour SOP (Parallel Dual-Cup)
Each formal experiment day runs **2 independent mixes** at the same temperature level, staggered by 10 minutes, placed side-by-side in the same proofing box and captured in the same camera frame:
- **0–15 min**: Pre-heat proofing box (turned on 20 min before session), weigh ingredients, knead Batch 1 (5 min) and pack 100.0 g into Cup A ($t=0$ photo); immediately mix/knead Batch 2 (5 min) and pack 100.0 g into Cup B ($t=0$ photo).
- **15–110 min**: Automatic 2-minute photo capture + 1-minute temperature logging. Check $t=0$, $t_{\text{mid}}$, and $t_{\text{pred}}$ photos immediately; on Test Days (Days 9–11), run `src/predict.py` or the web predictor right at $t_{\text{pred}}$ and timestamp the saved prediction before $T_{1.8}$ occurs. Stop 2 photos after both cups cross $R = 1.80$.
- **110–120 min**: Clean containers, export temperature CSV, copy photos to `assets/photos/<batch_id>/`, log measurements in `data/experiment_records.csv`.

### 2.3 Exact 12-Day Schedule (4 Weeks × 3 Days/Week)
| Week | Day | Session Type | Batches & Temperature | Key Deliverable |
|---|---|---|---|---|
| Week 1 | Day 1 | Setup & Pilot | `PILOT30_01` (30℃), `PILOT34_01` (34℃) | Verify box stability (±1℃), ruler legibility, lock hydration & $t_{\text{pred}}$ (20 or 16 min) |
| Week 1 | Day 2 | Modeling #1 | `DEV26_01`, `DEV26_02` (26℃) | Raw photos + temp CSV + CSV rows |
| Week 1 | Day 3 | Modeling #2 | `DEV30_01`, `DEV30_02` (30℃) | Raw photos + temp CSV + CSV rows |
| Week 2 | Day 4 | Modeling #3 | `DEV34_01`, `DEV34_02` (34℃) | Raw photos + temp CSV + CSV rows |
| Week 2 | Day 5 | Modeling #4 | `DEV26_03`, `DEV26_04` (26℃) | Raw photos + temp CSV + CSV rows |
| Week 2 | Day 6 | Modeling #5 | `DEV30_03`, `DEV30_04` (30℃) | Raw photos + temp CSV + CSV rows |
| Week 3 | Day 7 | Modeling #6 | `DEV34_03`, `DEV34_04` (34℃) | Complete 12 modeling batches |
| Week 3 | Day 8 | **AI Modeling Day** | No dough mixing | Run `train_model.py`, inspect CV MAE, freeze `models/model_weights.json` (git commit!) |
| Week 3 | Day 9 | Independent Test #1 | `TEST26_01`, `TEST26_02` (26℃) | Live predictions timestamped at $t_{\text{pred}}$, then actual $T_{1.8}$ recorded |
| Week 4 | Day 10 | Independent Test #2 | `TEST30_01`, `TEST30_02` (30℃) | Live predictions + actuals |
| Week 4 | Day 11 | Independent Test #3 | `TEST34_01`, `TEST34_02` (34℃) | Complete 6 holdout test batches; run `generate_charts.py` |
| Week 4 | Day 12 | **Mantou Validation & Wrap-Up** | `HOME_01` (300 g flour batch: 100 g sample cup + 300 g main dough) | Steam real white mantou at model-predicted time, capture cross-section photos, finalize report & PPT |

---

## 3. One-Shot Pre-Winter-Break Procurement List

Purchased **2–3 weeks before winter break** in a single batch. Home-owned items reused: kitchen scale (verify 0.1 g resolution; if only 1 g, add a ~35 RMB 0.1 g kitchen scale), smartphone, computer, kitchen steamer, mixing bowls.

| Category | Item | Required Spec & Pitfall Check | Qty | Estimated Cost (RMB) |
|---|---|---|---:|---:|
| Core Equipment | Small Transparent-Window Proofing Box (小型恒温发酵箱) | Range 25–40℃, front transparent window allowing side-view photo of 2 cups without opening door, inner width ≥ 22 cm, continuous timer ≥ 3 h; avoid 40℃-only yogurt makers | 1 | 260–350 |
| Precision Scale | 0.01 g Mini Digital Scale (精密电子秤) | Range 100–500 g, 0.01 g resolution, includes calibration weight (for 1.00 g yeast) | 1 | 35–45 |
| Observation Cups | Straight-Walled Transparent Square Containers | Food-grade, 400–500 mL, flat vertical walls (no taper/curve), inner width ~5 cm, height ≥ 12 cm (2 active + 2 spare) | 4 | 45–60 |
| Temp Logging | External-Probe USB/BLE Temperature Logger | External probe placed near mid-height air inside box, 1-min interval, CSV export, accuracy ≤ ±0.5℃ | 1 | 110–150 |
| Temp Spot Check | Food Probe Thermometer (探针食品温度计) | 0.1℃ resolution, for water temp and initial dough temp | 1 | 30–40 |
| Fixed Imaging | Desktop Phone Tripod + Small LED Fill Light + Black Matte Card | Stable height-adjustable mount facing container side, constant lighting, matte dark background | 1 set | 60–80 |
| Ruler & Labels | Transparent Adhesive Millimeter Ruler Stickers + Marker + Labels | Stick vertically along front outer edge of each cup | 1 set | 15–20 |
| Consumables | Jinshahe Household Wheat Flour (2.5 kg × 2, same lot) | Plain medium-protein wheat flour, not self-rising, no additives | 5 kg | 35–40 |
| Consumables | Angel Standard Active Dry Yeast (5 g sachets, same lot) | Plain/low-sugar type; 1 fresh sachet per experiment day | 20 sachets | 20–25 |
| Consumables | Bottled Purified Water (single brand) | Eliminates tap-water chlorine/mineral variance | 5 L | 10–15 |
| **Total** | | | | **~620–825 RMB** |

---

## 4. AI Modeling & Weight Serialization Architecture

### 4.1 Features & Prediction Target (Strict Causal Boundary)
All model inputs are computed strictly from data available at $t \le t_{\text{pred}}$:
1. `T_avg_early`: Mean ambient air temperature from $t=0$ to $t_{\text{pred}}$ (℃)
2. `R_early`: Mean 5-point height ratio at $t_{\text{pred}}$, $R(t_{\text{pred}}) = H(t_{\text{pred}})/H_0$
3. `slope_early`: Expansion rate from $t_{\text{mid}}$ to $t_{\text{pred}}$, $s = (R(t_{\text{pred}}) - R(t_{\text{mid}})) / (t_{\text{pred}} - t_{\text{mid}})$ (ratio/min)

- **Training target**: Remaining fermentation time $y = T_{1.8} - t_{\text{pred}}$ (minutes)
- **Reported prediction**: Total elapsed time from $t=0$, $\hat{T}_{1.8} = t_{\text{pred}} + \hat{y}$ (minutes)

### 4.2 Four-Method Benchmark
All four methods are fitted exclusively on the 12 modeling batches (`split == "train"`) and evaluated identically on the 6 independent holdout batches (`split == "test"`):
- **Method A (Fixed Timer)**: Median of $T_{1.8}$ across all 12 modeling batches.
- **Method B (Temperature Lookup)**: Per-temperature median of $T_{1.8}$ across the 4 modeling batches in each temperature group (nearest group lookup for continuous $T_{\text{avg}}$).
- **Method C (Linear Rate Extrapolation)**: $\hat{T}_{1.8} = t_{\text{pred}} + \frac{1.80 - R_{\text{early}}}{s}$. Marked invalid if $s \le 0$ or $H(t_{\text{pred}}) - H(t_{\text{mid}}) < 2.0\text{ mm}$ or $\hat{T}_{1.8} > 240\text{ min}$.
- **Method D (Physics-Informed Ridge Regression)**: `sklearn.pipeline.Pipeline([StandardScaler(), Ridge(alpha)])`.
  - Candidate hyperparameters: $\alpha \in \{0.1, 1.0, 10.0\}$.
  - Selection protocol: **`LeaveOneGroupOut`** grouped by `experiment_day_id` (6 folds of 2 batches each; scaler and Ridge fit strictly inside each fold). Select $\alpha$ minimizing CV MAE.
  - Final model: Refit on all 12 modeling batches using the winning $\alpha$.
  - Validity guard: If predicted remaining time $\hat{y} < 0$ or $\hat{T}_{1.8} > 240\text{ min}$, mark raw prediction invalid (never silently overwrite raw prediction with Method B; log fallback separately).

### 4.3 Serialized Weight Schema (`models/model_weights.json`)
The trained model and baseline rules are stored in a single human-readable, deterministic JSON file so that (1) every learned coefficient can be inspected and explained physically in the 综评 defense, (2) training is 100% reproducible, and (3) `index.html` can run live inference in the browser with zero backend:

```json
{
  "model_version": "v0.1-demo-synthetic",
  "is_demo_weights": true,
  "data_source": "data/demo_sample_data.csv",
  "created_at": "2026-12-18",
  "target_ratio": 1.8,
  "mid_minutes": 10,
  "window_minutes": 20,
  "valid_temp_range_c": [24.0, 36.0],
  "feature_names": ["T_avg_early", "R_early", "slope_early"],
  "scaler_mean": [30.0, 1.15, 0.010],
  "scaler_scale": [3.2, 0.08, 0.004],
  "weights": [-18.5, -9.2, -11.4],
  "bias": 52.0,
  "alpha": 1.0,
  "train_count": 12,
  "cv_mae_minutes": 3.5,
  "baselines": {
    "fixed_median": 72.0,
    "temp_lookup": { "26": 95.0, "30": 71.0, "34": 53.0 }
  },
  "evaluation_summary": {
    "test_count": 6,
    "mae_by_method": { "A_fixed": 15.0, "B_temp_lookup": 5.5, "C_linear_rate": 8.0, "D_ridge": 3.8 }
  }
}
```

### 4.4 Inference Formula (Shared by `src/predict.py` and `index.html`)
Given raw inputs $(T, R, s)$:
$$z_i = \frac{x_i - \mu_i}{\sigma_i}, \quad \hat{y} = b + \sum_{i=1}^{3} w_i z_i, \quad \hat{T}_{1.8} = t_{\text{pred}} + \hat{y}$$
Individual feature contributions $c_i = w_i z_i$ (in minutes relative to average dough) are also surfaced so users and examiners immediately see *why* the model predicts faster or slower fermentation.

---

## 5. Repository Structure & Deliverables (English Filenames Only)

```text
dough-fermentation-ai/
├── index.html                           # Interactive project portal + embedded live predictor (GitHub Pages)
├── README.md                            # Repo overview, quickstart, reproducibility commands, directory guide
├── requirements.txt                     # numpy, pandas, scikit-learn, matplotlib, python-pptx
├── .gitignore                           # Ignore __pycache__, .venv, OS junk, temp files
├── docs/
│   ├── superpowers/specs/
│   │   └── 2026-12-18-dough-fermentation-ai-design.md
│   ├── 01_procurement_list.md           # Detailed buying guide, search keywords, acceptance checklist
│   ├── 02_experiment_protocol.md        # 4-week 12-day x 2-hour SOP & troubleshooting
│   ├── 03_experiment_summary.md         # Structured results & mantou validation summary template
│   ├── 04_ai_methodology.md             # 4-method benchmark, Ridge math, weight physical meaning
│   ├── 05_research_paper_template.md    # Shanghai 综评 formal research report (academic structure)
│   └── 06_defense_slides_outline.md     # 14-slide defense script & high-frequency examiner Q&A
├── data/
│   ├── experiment_records.csv           # Empty 18-batch + 2-pilot + 1-home structured recording sheet
│   ├── photo_heights_template.csv       # Single-batch 5-point photo reading template (0..120 min)
│   └── demo_sample_data.csv             # Clearly labeled synthetic demo dataset to test pipeline pre-break
├── src/
│   ├── train_model.py                   # CSV -> LeaveOneGroupOut CV -> models/model_weights.json + metrics
│   ├── predict.py                       # CLI predictor loading models/model_weights.json (all 4 methods)
│   └── generate_charts.py               # Publication-quality PNG plots into assets/charts/
├── models/
│   └── model_weights.json               # Trained weights (initialized from demo data with is_demo_weights=true)
├── presentation/
│   ├── build_defense_deck.py            # Reproducible python-pptx generator script
│   └── defense_deck.pptx                # 14-slide Shanghai 综评 defense deck template
└── assets/
    ├── charts/                          # Generated PNG charts (method comparison, parity, weights, curves)
    └── photos/                          # Placeholder README for winter-break dough & mantou photos
```

### 5.1 Guide Portal (`index.html`) Design
- Clean, modern, print-friendly responsive single-page HTML/CSS/JS (zero external CDN dependencies so it works offline AND on GitHub Pages!).
- **6 Navigation Sections** (each with an executive summary card + clickable links to corresponding Markdown/CSV/Python/PPT files):
  1. **Getting Started**: Problem statement, 4-week roadmap visual timeline, and project goals.
  2. **Materials & Procurement**: Summary budget table (~620–825 RMB), top pitfalls, link to `docs/01_procurement_list.md`.
  3. **Experiment Protocol**: Interactive 4-week 12-day schedule overview + 2-hour SOP checklist, link to `docs/02_experiment_protocol.md`.
  4. **Data & Summary**: 12+6 dataset structure, real mantou steaming check, embedded chart preview cards (`assets/charts/*.png`), links to `docs/03_experiment_summary.md` & `data/experiment_records.csv`.
  5. **AI Application & Live Predictor**:
     - Visual explanation of the 3 physics features and standardized Ridge weights.
     - **Interactive Live Fermentation Predictor**: Loads `models/model_weights.json` via `fetch()` (with graceful inline fallback when opened via `file://`), displays a prominent **DEMO WEIGHTS / REAL WEIGHTS** status badge, lets users enter `T_avg`, `H_0`, `H_10`, `H_20` (automatically computing `R_20` and `slope`), and instantly outputs predictions from Methods A, B, C, and D plus a per-feature minute-contribution bar breakdown and range/validity warnings.
  6. **Paper & Defense PPT**: Shanghai 综评 report structure, defense tips, links to `docs/05_research_paper_template.md`, `docs/06_defense_slides_outline.md`, and `presentation/defense_deck.pptx`.

### 5.2 Defense PPT (`presentation/defense_deck.pptx`) Design
Generated reproducibly via `presentation/build_defense_deck.py` (`python-pptx`), 16:9 widescreen, consistent warm-navy & wheat-gold visual theme, 14 slides:
1. Title Slide (Topic, Author/Date placeholder, GitHub QR placeholder)
2. Everyday Problem & Motivation (Why fixed recipes fail across seasons)
3. Literature Review & Our Differentiation (2020/2025 studies vs. low-cost home method)
4. Research Questions & Experimental Hypothesis
5. Controlled Experiment Design (Recipe, 26/30/34℃, 5-point height ratio $R=1.80$)
6. 4-Week Schedule & Experimental Setup (Photo placeholder for proofing box & cups)
7. Data Hygiene & Leakage Prevention (12 modeling + 6 holdout on new days, `LeaveOneGroupOut`)
8. Fermentation Curves Across Temperatures (Chart from `assets/charts/`)
9. Four Prediction Methods & Physics-Informed Ridge Model
10. Model Weights & Physical Interpretation (Weight contribution chart)
11. Independent Holdout Test Results (4-method MAE comparison & parity plot)
12. Real-World Mantou Steaming Validation (300 g dough & cross-section photo placeholder)
13. Error Analysis, Limitations & Honest Reflection
14. Summary, Open-Source Reproducibility & Live Web Demo

---

## 6. Verification & Reproducibility Plan

Before completing implementation, the entire pipeline will be verified end-to-end on `data/demo_sample_data.csv` (clearly marked `is_demo_weights: true`):
1. Run `python3 src/train_model.py --data data/demo_sample_data.csv --out models/model_weights.json` twice and confirm deterministic identical weights and CV/test MAE outputs.
2. Run `python3 src/predict.py` on sample inputs and verify numerical parity against the JavaScript inference formula in `index.html`.
3. Run `python3 src/generate_charts.py --data data/demo_sample_data.csv --weights models/model_weights.json --out-dir assets/charts` and verify all PNG charts render cleanly without clipping or font overlap.
4. Run `python3 presentation/build_defense_deck.py` and verify `presentation/defense_deck.pptx` builds cleanly with 14 slides.
5. Verify every file path referenced by `index.html` and `README.md` exists and uses English-only filenames.
