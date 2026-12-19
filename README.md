# Manufacturing Quality Intelligence: Defect Detection & Root Cause Analysis

An end-to-end, reproducible Data Science and Machine Learning portfolio project built on the **UCI Steel Plates Faults Dataset (ID: 198)**. It combines automated data ingestion and validation, exploratory data analysis (EDA), MySQL analytics, multiclass fault classification, unsupervised anomaly detection, statistical explainability, a 5-page Streamlit web app, and a Power BI setup guide.

> **Important Transparency Note on Results:** No metrics, accuracy scores, or findings in this repository are fabricated or hardcoded. Run `python -m src.run_pipeline` in your Python environment to download the live UCI dataset and populate all actual results, charts, CSVs, and model artifacts.

---

## 1. Business Problem

Surface defects in steel plates increase scrap rates, rework cost, and customer warranty risk. Manual visual inspection is slow and inconsistent across inspectors. Automated defect classification and anomaly flagging help quality teams:
- Categorize detected surface anomalies quickly into known fault types.
- Prioritize statistically unusual plates for secondary engineering review.
- Quantify which measured geometric, spatial, and luminosity attributes correlate most strongly with specific fault categories.

## 2. Project Objectives

1. Programmatically ingest, validate, and clean the UCI Steel Plates Faults dataset while keeping raw data untouched.
2. Perform thorough EDA and save reproducible visual reports.
3. Build a MySQL 8.0+ analytics script covering aggregations, `CASE WHEN`, CTEs, ranking, and window functions.
4. Train, tune, and compare four multiclass classifiers with strict data-leakage prevention and macro F1-score as the primary metric.
5. Implement unsupervised anomaly detection using Isolation Forest and compare flagged observations with known labels.
6. Perform statistical explainability (`Random Forest` importance, held-out permutation importance, Kruskal-Wallis tests, and class-wise z-scores) while clearly separating statistical association from confirmed causation.
7. Deliver a 5-page interactive Streamlit application and Power BI-ready CSV exports + DAX guide.

## 3. Dataset Source & Limitations

- **Dataset:** [UCI Steel Plates Faults (Dataset ID: 198)](https://archive.ics.uci.edu/dataset/198/steel+plates+faults)
- **Expected Scale (verify after running):** ~1,941 samples, 27 numerical/binary input features, 7 mutually exclusive one-hot target classes (`Pastry`, `Z_Scratch`, `K_Scatch`, `Stains`, `Dirtiness`, `Bumps`, `Other_Faults`).
  - *Note:* `K_Scatch` and `Length_of_Conveyer` match the exact original UCI column spellings.
- **Limitations:**
  - The dataset contains inspection-image measurements, steel type (`A300` / `A400`), plate thickness, and conveyer length — **not** full manufacturing process logs, rolling temperatures, equipment IDs, timestamps, or operator shifts.
  - All root cause analysis outputs identify **statistical associations**, not confirmed physical root causes.
  - Anomaly flags identify **unusual feature combinations**, not automatically defective products.

## 4. Architecture

```text
UCI ML Repository (ucimlrepo, ID=198)
        │
        ▼
[src/preprocessing.py] ──► data/raw/ (untouched) & data/processed/
        │
        ├──► [src/eda.py] ─────────────────► reports/figures/ (01–06) + stats CSVs
        ├──► [src/train_model.py] ─────────► models/best_fault_classifier.joblib + CV/Test reports
        ├──► [src/anomaly_detection.py] ───► models/isolation_forest_pipeline.joblib + anomaly CSV
        ├──► [src/root_cause_analysis.py] ─► reports/root_cause_investigation.md + figures (12–13)
        └──► [src/run_pipeline.py] ────────► data/processed/powerbi/*.csv
                                                    │
                    ┌───────────────────────────────┴───────────────────────────────┐
                    ▼                                                               ▼
          [sql/quality_analysis.sql]                                      [dashboard/app.py]
            (MySQL 8.0+ Analytics)                                         (5-Page Streamlit)
```

## 5. Technology Stack

- **Language:** Python 3.10+
- **Data Handling & Stats:** `ucimlrepo`, Pandas, NumPy, SciPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** scikit-learn (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `IsolationForest`), `joblib`
- **SQL:** MySQL 8.0+ (CTEs, window functions, `CASE WHEN`)
- **BI & Web App:** Streamlit, Power BI Desktop (CSV exports + DAX guide)
- **Testing:** `pytest`

## 6. Folder Structure

```text
Manufacturing-Quality-Intelligence/
├── data/
│   ├── raw/                        # Untouched UCI CSV & metadata JSON (created by script)
│   └── processed/                  # Cleaned dataset, holdout test split, anomaly results, powerbi/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_model_training.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Download, validate, clean, decode targets
│   ├── eda.py                      # EDA figures & statistical summaries
│   ├── train_model.py              # Stratified CV, RF tuning, 4-model comparison, joblib export
│   ├── predict.py                  # Validated single & batch inference
│   ├── anomaly_detection.py        # Scaled Isolation Forest + PCA/fault charts
│   ├── root_cause_analysis.py      # Gini + permutation importance, Kruskal-Wallis, z-scores
│   └── run_pipeline.py             # Runs all stages end-to-end + exports Power BI CSVs
├── sql/
│   └── quality_analysis.sql        # MySQL 8.0+ queries & table load instructions
├── models/                         # Saved joblib pipelines & model_metadata.json
├── dashboard/
│   └── app.py                      # 5-page Streamlit application
├── reports/
│   ├── figures/                    # Saved PNG charts
│   └── powerbi_dashboard_guide.md  # Setup instructions, layout & DAX measures
├── tests/
│   └── test_pipeline.py            # Offline unit tests + optional UCI integration test
├── requirements.txt
└── README.md
```

## 7. Installation

```bash
cd Manufacturing-Quality-Intelligence
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 8. Running the Project

### Option A: Run the Complete End-to-End Pipeline (Recommended)
```bash
python -m src.run_pipeline
```
This downloads the dataset, validates and cleans it, creates all 13 figures, trains/tunes/evaluates all 4 classifiers, runs Isolation Forest, writes the root cause investigation report, and exports Power BI-ready CSV files.

### Option B: Run Individual Modules
```bash
python -m src.preprocessing
python -m src.eda
python -m src.train_model
python -m src.anomaly_detection
python -m src.root_cause_analysis
```

### Run Jupyter Notebooks
```bash
jupyter notebook
```
Execute in order: `01_data_understanding.ipynb` → `02_eda.ipynb` → `03_feature_engineering.ipynb` → `04_model_training.ipynb`.

### Launch the Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```

### Run Automated Tests
```bash
pytest -v
```

### Run SQL Analytics (MySQL 8.0+)
After running `python -m src.run_pipeline`, import `data/processed/powerbi/steel_plates_powerbi.csv` using the instructions inside `sql/quality_analysis.sql`.

## 9. Evaluation Results (Populate After Execution)

Run `python -m src.run_pipeline` to generate actual verified outputs in:
- **Dataset Validation:** `reports/data_validation_summary.json`
- **Model Comparison:** `reports/model_comparison.csv`
- **Per-Class Reports:** `reports/classification_reports.json`
- **Anomaly Detection Summary:** `reports/anomaly_summary.json`
- **Root Cause Investigation Report:** `reports/root_cause_investigation.md`

### Key Evaluation Design Decisions
- **Stratified 80/20 split** performed *before* any imputation, scaling, or tuning.
- **No test-set leakage:** Best model is selected strictly by **5-fold stratified CV Macro F1-score** on the training split.
- **Class imbalance handling:** Balanced class weights (`LogisticRegression`, `DecisionTree`, `RandomForest`) and balanced sample weights (`GradientBoosting`).

## 10. Dashboard Screenshots

After launching Streamlit and building your Power BI Desktop report (see `reports/powerbi_dashboard_guide.md`), save screenshots to `reports/figures/` and embed them here:
- `reports/figures/streamlit_overview.png`
- `reports/figures/streamlit_prediction.png`
- `reports/figures/powerbi_overview.png`

## 11. Implementation Progress Summary

- [x] Folder structure & modular architecture
- [x] Data ingestion, validation & preprocessing (`src/preprocessing.py`)
- [x] Exploratory Data Analysis generator (`src/eda.py`)
- [x] Multiclass classification & RF tuning (`src/train_model.py`, `src/predict.py`)
- [x] Isolation Forest anomaly detection (`src/anomaly_detection.py`)
- [x] Statistical root cause investigation (`src/root_cause_analysis.py`)
- [x] MySQL 8.0+ SQL queries (`sql/quality_analysis.sql`)
- [x] Power BI setup guide & DAX measures (`reports/powerbi_dashboard_guide.md`)
- [x] 5-page Streamlit application (`dashboard/app.py`)
- [x] Four Jupyter notebooks (`notebooks/01–04*.ipynb`)
- [x] Automated pytest suite (`tests/test_pipeline.py`)
- [ ] **Manual Execution Pending:** Run `python -m src.run_pipeline`, execute notebooks, run `pytest -v`, verify Streamlit startup, and build `.pbix` in Power BI Desktop *(shell execution via `powershell` was unavailable in the authoring environment).*

## 12. Future Improvements

- Evaluate gradient boosted libraries (`XGBoost`, `LightGBM`, `CatBoost`) using the same leakage-free CV setup.
- Add SHAP values for local per-plate explanations inside Streamlit.
- Integrate time-series production logs, machine IDs, and temperature/pressure sensors if available to enable true causal analysis.
- Containerize the Streamlit app with Docker and add GitHub Actions CI for `pytest`.
