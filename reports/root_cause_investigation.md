# Root Cause Investigation & Statistical Association Report

> **Methodological Caution:** The UCI Steel Plates Faults dataset provides geometric, spatial,
> luminosity, plate-thickness, conveyer-length, and steel-type attributes extracted from inspection images.
> It does **not** contain complete manufacturing process logs, rolling temperatures, equipment IDs,
> operator shifts, maintenance records, or timestamps. Therefore, all findings below describe
> **statistical associations** with fault labels — **not confirmed physical root causes**.

Total analyzed samples: **1941**

## 1. Top 10 Features — Random Forest Impurity Importance

| Rank | Feature | RF Importance | Permutation Importance (Macro F1) | Permutation Std |
|---:|---|---:|---:|---:|
| 1 | `Length_of_Conveyer` | 0.0649 | 0.0889 | 0.0133 |
| 2 | `Pixels_Areas` | 0.0620 | -0.0071 | 0.0044 |
| 3 | `LogOfAreas` | 0.0574 | -0.0042 | 0.0034 |
| 4 | `Outside_X_Index` | 0.0530 | 0.0139 | 0.0045 |
| 5 | `Sum_of_Luminosity` | 0.0494 | -0.0057 | 0.0051 |
| 6 | `Log_X_Index` | 0.0469 | 0.0094 | 0.0061 |
| 7 | `Steel_Plate_Thickness` | 0.0445 | 0.0277 | 0.0093 |
| 8 | `Orientation_Index` | 0.0443 | 0.0156 | 0.0100 |
| 9 | `X_Minimum` | 0.0440 | 0.0190 | 0.0071 |
| 10 | `X_Maximum` | 0.0437 | 0.0181 | 0.0102 |

## 2. Top 10 Features — Held-Out Permutation Importance (Macro F1)

Permutation importance measures how much test-set macro F1 drops when each feature is randomly shuffled,
reducing the bias impurity importance can exhibit toward high-cardinality continuous features.

| Rank | Feature | Mean F1 Drop | Std |
|---:|---|---:|---:|
| 1 | `Length_of_Conveyer` | 0.0889 | 0.0133 |
| 2 | `Steel_Plate_Thickness` | 0.0277 | 0.0093 |
| 3 | `TypeOfSteel_A400` | 0.0215 | 0.0086 |
| 4 | `TypeOfSteel_A300` | 0.0195 | 0.0094 |
| 5 | `X_Minimum` | 0.0190 | 0.0071 |
| 6 | `Minimum_of_Luminosity` | 0.0187 | 0.0073 |
| 7 | `X_Maximum` | 0.0181 | 0.0102 |
| 8 | `Orientation_Index` | 0.0156 | 0.0100 |
| 9 | `Edges_Y_Index` | 0.0144 | 0.0081 |
| 10 | `Outside_X_Index` | 0.0139 | 0.0045 |

## 3. Most Distinctive Feature Deviations by Fault Category (Z-Scores)

For each fault category, the table highlights the three features whose class mean differs most
from the overall dataset average (positive = higher than average, negative = lower than average).

- **Bumps**: `TypeOfSteel_A300` (+0.60 SD), `TypeOfSteel_A400` (-0.60 SD), `Square_Index` (+0.51 SD)
- **Dirtiness**: `Square_Index` (-1.25 SD), `Edges_X_Index` (-1.06 SD), `Orientation_Index` (+1.02 SD)
- **K_Scratch**: `Log_X_Index` (+1.47 SD), `LogOfAreas` (+1.40 SD), `Outside_X_Index` (+1.26 SD)
- **Other_Faults**: `Steel_Plate_Thickness` (+0.43 SD), `Minimum_of_Luminosity` (+0.31 SD), `Sum_of_Luminosity` (-0.28 SD)
- **Pastry**: `Orientation_Index` (+1.11 SD), `Outside_Global_Index` (+0.82 SD), `Square_Index` (-0.82 SD)
- **Stains**: `Log_Y_Index` (-1.64 SD), `LogOfAreas` (-1.59 SD), `SigmoidOfAreas` (-1.29 SD)
- **Z_Scratch**: `TypeOfSteel_A300` (+1.03 SD), `TypeOfSteel_A400` (-1.03 SD), `X_Maximum` (-0.78 SD)

## 4. Kruskal-Wallis Non-Parametric Tests Across Fault Categories

- **27 out of 27** features show statistically significant distribution differences
  across the 7 fault categories at alpha = 0.05 (unadjusted).
- Full results are saved in `reports/kruskal_wallis_feature_tests.csv`.

## 5. Recommended Areas for Further Physical Quality Investigation

Because statistical separation alone cannot identify why a defect occurred, engineering teams should
pair these visual/geometric indicators with upstream process data:

1. **Steel grade & thickness tracking:** Investigate whether specific defect signatures cluster around
   A300 vs A400 production runs or certain `Steel_Plate_Thickness` ranges.
2. **Conveyer / handling inspection:** Examine whether elevated `Length_of_Conveyer` values correspond
   to specific rolling lines or mechanical contact zones.
3. **Spatial defect mapping:** Cluster `X_Minimum`/`Y_Minimum` and `Edges_Index` measurements against
   physical roller width/edge positions to check for localized mechanical wear.
4. **Optical / surface luminosity calibration:** Review lighting and camera calibration when `Luminosity_Index`
   or `Sum_of_Luminosity` shifts sharply for rare fault classes.
5. **Collect missing process context:** Add timestamps, furnace/mill IDs, roll-change logs, and chemical
   composition records before attempting true causal root-cause modeling.
