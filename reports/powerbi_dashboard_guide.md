# Power BI Dashboard Setup Guide

> **Transparency Note:** Power BI Desktop `.pbix` binary files cannot be authored programmatically without Power BI Desktop installed. This guide provides the exact processed CSV exports, data model schema, DAX measures, visual layout, and slicer design so you can build the interactive dashboard in Power BI Desktop in ~15–20 minutes.

## 1. Prerequisites

1. Run the Python pipeline first to generate the Power BI-ready CSV exports:
   ```bash
   python -m src.run_pipeline
   ```
2. Verify the following CSV files exist in `data/processed/powerbi/`:
   - `steel_plates_powerbi.csv` (main fact table: features + `fault_type` + `steel_type` + anomaly flags/scores)
   - `fault_summary_powerbi.csv` (pre-aggregated summary by fault category)
   - `model_comparison.csv` (actual CV and test metrics across the 4 classifiers)
   - `feature_importance_summary.csv` (Random Forest Gini and held-out permutation importances)
   - `kruskal_wallis_feature_tests.csv` (statistical test results across fault types)

## 2. Importing Data into Power BI Desktop

1. Open **Power BI Desktop**.
2. Click **Home → Get Data → Text/CSV**.
3. Import each CSV from `data/processed/powerbi/`.
4. Click **Transform Data** (Power Query) and confirm data types:
   - `sample_id`: Whole Number
   - `fault_type`, `steel_type`, `anomaly_label`: Text
   - `is_anomaly`, `anomaly_flag`: Whole Number
   - Continuous indexes & `anomaly_score`: Decimal Number
5. Click **Close & Apply**.

### Recommended Model Relationships
- Connect `fault_summary_powerbi[fault_type]` (1) → `steel_plates_powerbi[fault_type]` (*) *(Optional: you can also compute everything directly from `steel_plates_powerbi` using DAX.)*

## 3. Core DAX Measures

Create a dedicated measure table (or store inside `steel_plates_powerbi`):

```dax
Total Inspected Samples =
COUNTROWS ( steel_plates_powerbi )

Fault Category Count =
DISTINCTCOUNT ( steel_plates_powerbi[fault_type] )

Most Frequent Fault Category =
VAR SummaryTable =
    SUMMARIZE (
        steel_plates_powerbi,
        steel_plates_powerbi[fault_type],
        "Cnt", COUNTROWS ( steel_plates_powerbi )
    )
VAR TopRow = TOPN ( 1, SummaryTable, [Cnt], DESC )
RETURN
    MAXX ( TopRow, steel_plates_powerbi[fault_type] )

Anomaly Count =
CALCULATE (
    COUNTROWS ( steel_plates_powerbi ),
    steel_plates_powerbi[is_anomaly] = 1
)

Anomaly Rate (%) =
DIVIDE ( [Anomaly Count], [Total Inspected Samples], 0 ) * 100

Fault Share (%) =
DIVIDE (
    COUNTROWS ( steel_plates_powerbi ),
    CALCULATE ( COUNTROWS ( steel_plates_powerbi ), ALLSELECTED ( steel_plates_powerbi ) ),
    0
) * 100

Avg Plate Thickness =
AVERAGE ( steel_plates_powerbi[Steel_Plate_Thickness] )

Avg Log Defect Area =
AVERAGE ( steel_plates_powerbi[LogOfAreas] )

Avg Luminosity Index =
AVERAGE ( steel_plates_powerbi[Luminosity_Index] )

Avg Anomaly Score =
AVERAGE ( steel_plates_powerbi[anomaly_score] )
```

## 4. Recommended Dashboard Layout

### Page 1 — Executive Quality Overview
- **Top Row (4 KPI Cards):**
  1. `[Total Inspected Samples]`
  2. `[Fault Category Count]`
  3. `[Most Frequent Fault Category]`
  4. `[Anomaly Count]` *(subtitle: `[Anomaly Rate (%)]`)*
- **Middle Row:**
  - **Bar Chart:** Fault Category Distribution (`fault_type` vs `[Total Inspected Samples]` with tooltip `[Fault Share (%)]`)
  - **100% Stacked Column Chart:** Fault Category Share by Steel Type (`steel_type` vs `fault_type`)
- **Bottom Row:**
  - **Clustered Column Chart:** Fault Category Comparison (`Avg Plate Thickness` or `Avg Log Defect Area` across `fault_type`)
  - **Matrix Table:** Fault Category summary (`fault_type`, count, share %, anomaly count, anomaly rate %)

### Page 2 — Feature & Correlation Insights
- **Scatter Plot:** `LogOfAreas` (X) vs `Luminosity_Index` (Y), legend = `fault_type`, tooltip = `sample_id`, `Steel_Plate_Thickness`, `Edges_Index`
- **Horizontal Bar Chart:** Top 15 features from `feature_importance_summary.csv` (`feature` vs `permutation_importance_mean`)
- **Column Chart:** Average `Steel_Plate_Thickness` and `Length_of_Conveyer` by `fault_type`
- **Text Callout:** Add the dataset limitation note clearly stating that associations do not establish physical causation.

### Page 3 — Anomaly Detection Summary
- **KPI Cards:** `[Anomaly Count]`, `[Anomaly Rate (%)]`, `[Avg Anomaly Score]`
- **Histogram / Column Chart:** Distribution of `anomaly_score` colored by `anomaly_label`
- **Bar Chart:** `anomaly_count` and `[Anomaly Rate (%)]` by `fault_type`
- **Detail Table:** Filtered to `is_anomaly = 1` showing `sample_id`, `fault_type`, `steel_type`, `Steel_Plate_Thickness`, `Pixels_Areas`, `anomaly_score` (sorted ascending so the most unusual observations appear first)

### Page 4 — Model Performance (Optional Technical Page)
- Load `model_comparison.csv`
- **Clustered Bar Chart:** `model` vs `cv_f1_macro_mean`, `test_f1_macro`, `test_accuracy`
- **Summary Table:** Full precision, recall, F1, and selection rationale

## 5. Slicers & Interactive Filters

Place on the left sidebar (synced across Pages 1–3 via **View → Sync Slicers**):
1. `fault_type` (Multi-select dropdown / tile slicer)
2. `steel_type` (`A300` vs `A400`)
3. `anomaly_label` (`Normal` vs `Anomaly`)
4. `Steel_Plate_Thickness` (Numeric range slider)
5. `Length_of_Conveyer` (Numeric range slider)

## 6. Exporting Screenshots for GitHub README

Once built in Power BI Desktop, save screenshots to `reports/figures/powerbi_overview.png` and `reports/figures/powerbi_anomalies.png` and reference them in `README.md`.
