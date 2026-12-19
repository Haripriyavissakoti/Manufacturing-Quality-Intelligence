-- =============================================================================
-- MANUFACTURING QUALITY INTELLIGENCE: SQL ANALYSIS (MySQL 8.0+ Compatible)
-- Dataset: UCI Steel Plates Faults (ID: 198)
-- Source File: data/processed/powerbi/steel_plates_powerbi.csv
--
-- IMPORTANT:
-- Only columns that actually exist in the processed Steel Plates Faults
-- dataset (plus derived fault_type, steel_type, and Isolation Forest outputs)
-- are used here. No synthetic machine, shift, factory, or timestamp columns
-- are invented.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. DATABASE & TABLE CREATION
-- -----------------------------------------------------------------------------
CREATE DATABASE IF NOT EXISTS manufacturing_quality;
USE manufacturing_quality;

DROP TABLE IF EXISTS steel_plate_inspections;

CREATE TABLE steel_plate_inspections (
    sample_id               INT PRIMARY KEY,
    X_Minimum               INT NOT NULL,
    X_Maximum               INT NOT NULL,
    Y_Minimum               BIGINT NOT NULL,
    Y_Maximum               BIGINT NOT NULL,
    Pixels_Areas            INT NOT NULL,
    X_Perimeter             INT NOT NULL,
    Y_Perimeter             INT NOT NULL,
    Sum_of_Luminosity       BIGINT NOT NULL,
    Minimum_of_Luminosity   INT NOT NULL,
    Maximum_of_Luminosity   INT NOT NULL,
    Length_of_Conveyer      INT NOT NULL,
    TypeOfSteel_A300        TINYINT NOT NULL,
    TypeOfSteel_A400        TINYINT NOT NULL,
    Steel_Plate_Thickness   INT NOT NULL,
    Edges_Index             DECIMAL(10, 4) NOT NULL,
    Empty_Index             DECIMAL(10, 4) NOT NULL,
    Square_Index            DECIMAL(10, 4) NOT NULL,
    Outside_X_Index         DECIMAL(10, 4) NOT NULL,
    Edges_X_Index           DECIMAL(10, 4) NOT NULL,
    Edges_Y_Index           DECIMAL(10, 4) NOT NULL,
    Outside_Global_Index    DECIMAL(10, 4) NOT NULL,
    LogOfAreas              DECIMAL(10, 4) NOT NULL,
    Log_X_Index             DECIMAL(10, 4) NOT NULL,
    Log_Y_Index             DECIMAL(10, 4) NOT NULL,
    Orientation_Index       DECIMAL(10, 4) NOT NULL,
    Luminosity_Index        DECIMAL(10, 4) NOT NULL,
    SigmoidOfAreas          DECIMAL(10, 4) NOT NULL,
    Pastry                  TINYINT NOT NULL,
    Z_Scratch               TINYINT NOT NULL,
    K_Scatch                TINYINT NOT NULL,
    Stains                  TINYINT NOT NULL,
    Dirtiness               TINYINT NOT NULL,
    Bumps                   TINYINT NOT NULL,
    Other_Faults            TINYINT NOT NULL,
    fault_type              VARCHAR(30) NOT NULL,
    steel_type              VARCHAR(10) NOT NULL,
    anomaly_flag            TINYINT NOT NULL,
    is_anomaly              TINYINT NOT NULL,
    anomaly_label           VARCHAR(15) NOT NULL,
    anomaly_score           DECIMAL(10, 5) NOT NULL
);

-- -----------------------------------------------------------------------------
-- 2. DATA LOADING INSTRUCTIONS (MySQL 8.0+)
-- -----------------------------------------------------------------------------
-- Option A (MySQL CLI with local_infile enabled):
--   mysql --local-infile=1 -u root -p manufacturing_quality
--   SET GLOBAL local_infile = 1;
--
--   LOAD DATA LOCAL INFILE '/absolute/path/to/Manufacturing-Quality-Intelligence/data/processed/powerbi/steel_plates_powerbi.csv'
--   INTO TABLE steel_plate_inspections
--   FIELDS TERMINATED BY ','
--   OPTIONALLY ENCLOSED BY '"'
--   LINES TERMINATED BY '\n'
--   IGNORE 1 LINES;
--
-- Option B (MySQL Workbench):
--   Right-click table `steel_plate_inspections` -> Table Data Import Wizard
--   -> Select `data/processed/powerbi/steel_plates_powerbi.csv`.
--
-- NOTE: If loading `data/processed/steel_plates_faults_processed.csv` before
-- running anomaly detection, omit the final 4 anomaly columns from CREATE TABLE.

-- -----------------------------------------------------------------------------
-- 3. TOTAL INSPECTED SAMPLES & BASIC SANITY CHECKS
-- -----------------------------------------------------------------------------
SELECT
    COUNT(*) AS total_inspected_samples,
    COUNT(DISTINCT fault_type) AS distinct_fault_categories,
    SUM(is_anomaly) AS flagged_unusual_samples,
    ROUND(SUM(is_anomaly) * 100.0 / COUNT(*), 2) AS flagged_unusual_pct
FROM steel_plate_inspections;

-- Verify one-hot target integrity (should return 0 rows).
SELECT sample_id, (Pastry + Z_Scratch + K_Scatch + Stains + Dirtiness + Bumps + Other_Faults) AS target_sum
FROM steel_plate_inspections
WHERE (Pastry + Z_Scratch + K_Scatch + Stains + Dirtiness + Bumps + Other_Faults) <> 1;

-- -----------------------------------------------------------------------------
-- 4. FAULT CATEGORY COUNTS & PERCENTAGES
-- -----------------------------------------------------------------------------
SELECT
    fault_type,
    COUNT(*) AS fault_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS fault_percentage
FROM steel_plate_inspections
GROUP BY fault_type
ORDER BY fault_count DESC;

-- -----------------------------------------------------------------------------
-- 5. FEATURE-WISE AVERAGES BY FAULT CATEGORY
-- -----------------------------------------------------------------------------
SELECT
    fault_type,
    COUNT(*) AS sample_count,
    ROUND(AVG(Pixels_Areas), 2) AS avg_pixels_areas,
    ROUND(AVG(LogOfAreas), 3) AS avg_log_of_areas,
    ROUND(AVG(Steel_Plate_Thickness), 2) AS avg_plate_thickness,
    ROUND(AVG(Length_of_Conveyer), 2) AS avg_conveyer_length,
    ROUND(AVG(Edges_Index), 3) AS avg_edges_index,
    ROUND(AVG(Empty_Index), 3) AS avg_empty_index,
    ROUND(AVG(Square_Index), 3) AS avg_square_index,
    ROUND(AVG(Orientation_Index), 3) AS avg_orientation_index,
    ROUND(AVG(Luminosity_Index), 3) AS avg_luminosity_index
FROM steel_plate_inspections
GROUP BY fault_type
ORDER BY sample_count DESC;

-- -----------------------------------------------------------------------------
-- 6. QUALITY DISTRIBUTION BY STEEL TYPE (A300 vs A400)
-- -----------------------------------------------------------------------------
SELECT
    steel_type,
    fault_type,
    COUNT(*) AS sample_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (PARTITION BY steel_type), 2) AS pct_within_steel_type
FROM steel_plate_inspections
GROUP BY steel_type, fault_type
ORDER BY steel_type, sample_count DESC;

-- -----------------------------------------------------------------------------
-- 7. RANKING FAULT CATEGORIES (RANK & DENSE_RANK)
-- -----------------------------------------------------------------------------
SELECT
    fault_type,
    COUNT(*) AS sample_count,
    ROUND(AVG(Pixels_Areas), 1) AS avg_defect_area_px,
    RANK() OVER (ORDER BY COUNT(*) DESC) AS frequency_rank,
    DENSE_RANK() OVER (ORDER BY AVG(Pixels_Areas) DESC) AS avg_area_rank,
    RANK() OVER (ORDER BY AVG(is_anomaly) DESC) AS anomaly_rate_rank
FROM steel_plate_inspections
GROUP BY fault_type
ORDER BY frequency_rank;

-- -----------------------------------------------------------------------------
-- 8. CONDITIONAL QUALITY SUMMARIES USING CASE WHEN
-- -----------------------------------------------------------------------------
-- Bucket observations by observed Steel_Plate_Thickness and defect pixel size.
SELECT
    CASE
        WHEN Steel_Plate_Thickness <= 50 THEN 'Thin (<= 50)'
        WHEN Steel_Plate_Thickness <= 100 THEN 'Medium (51-100)'
        WHEN Steel_Plate_Thickness <= 200 THEN 'Thick (101-200)'
        ELSE 'Very Thick (> 200)'
    END AS thickness_band,
    COUNT(*) AS total_samples,
    SUM(CASE WHEN fault_type = 'Other_Faults' THEN 1 ELSE 0 END) AS other_faults_cnt,
    SUM(CASE WHEN fault_type = 'Bumps' THEN 1 ELSE 0 END) AS bumps_cnt,
    SUM(CASE WHEN fault_type = 'K_Scatch' THEN 1 ELSE 0 END) AS k_scatch_cnt,
    SUM(CASE WHEN fault_type = 'Z_Scratch' THEN 1 ELSE 0 END) AS z_scratch_cnt,
    SUM(CASE WHEN fault_type = 'Pastry' THEN 1 ELSE 0 END) AS pastry_cnt,
    SUM(CASE WHEN fault_type = 'Stains' THEN 1 ELSE 0 END) AS stains_cnt,
    SUM(CASE WHEN fault_type = 'Dirtiness' THEN 1 ELSE 0 END) AS dirtiness_cnt,
    ROUND(SUM(CASE WHEN is_anomaly = 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS unusual_obs_pct
FROM steel_plate_inspections
GROUP BY thickness_band
ORDER BY MIN(Steel_Plate_Thickness);

-- -----------------------------------------------------------------------------
-- 9. CTE-BASED ANALYSIS: FAULT PROFILE VS OVERALL DATASET AVERAGE
-- -----------------------------------------------------------------------------
WITH overall_stats AS (
    SELECT
        AVG(LogOfAreas) AS global_avg_log_area,
        AVG(Steel_Plate_Thickness) AS global_avg_thickness,
        AVG(Luminosity_Index) AS global_avg_luminosity,
        AVG(is_anomaly) * 100.0 AS global_anomaly_pct
    FROM steel_plate_inspections
),
fault_stats AS (
    SELECT
        fault_type,
        COUNT(*) AS sample_count,
        AVG(LogOfAreas) AS fault_avg_log_area,
        AVG(Steel_Plate_Thickness) AS fault_avg_thickness,
        AVG(Luminosity_Index) AS fault_avg_luminosity,
        AVG(is_anomaly) * 100.0 AS fault_anomaly_pct
    FROM steel_plate_inspections
    GROUP BY fault_type
)
SELECT
    f.fault_type,
    f.sample_count,
    ROUND(f.fault_avg_log_area - o.global_avg_log_area, 3) AS diff_log_area_vs_global,
    ROUND(f.fault_avg_thickness - o.global_avg_thickness, 2) AS diff_thickness_vs_global,
    ROUND(f.fault_avg_luminosity - o.global_avg_luminosity, 3) AS diff_luminosity_vs_global,
    ROUND(f.fault_anomaly_pct, 2) AS fault_anomaly_pct,
    ROUND(f.fault_anomaly_pct - o.global_anomaly_pct, 2) AS diff_anomaly_pct_vs_global
FROM fault_stats f
CROSS JOIN overall_stats o
ORDER BY f.sample_count DESC;

-- -----------------------------------------------------------------------------
-- 10. WINDOW FUNCTION EXAMPLES: CUMULATIVE SHARE (PARETO) & TOP UNUSUAL SAMPLES
-- -----------------------------------------------------------------------------
-- Pareto / cumulative percentage of fault categories.
WITH category_counts AS (
    SELECT
        fault_type,
        COUNT(*) AS fault_count
    FROM steel_plate_inspections
    GROUP BY fault_type
)
SELECT
    fault_type,
    fault_count,
    ROUND(fault_count * 100.0 / SUM(fault_count) OVER (), 2) AS share_pct,
    ROUND(
        SUM(fault_count) OVER (ORDER BY fault_count DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        * 100.0 / SUM(fault_count) OVER (),
        2
    ) AS cumulative_share_pct
FROM category_counts
ORDER BY fault_count DESC;

-- Top 3 most unusual (lowest Isolation Forest decision score) samples per fault type.
WITH ranked_anomalies AS (
    SELECT
        sample_id,
        fault_type,
        steel_type,
        Steel_Plate_Thickness,
        Pixels_Areas,
        anomaly_label,
        anomaly_score,
        ROW_NUMBER() OVER (PARTITION BY fault_type ORDER BY anomaly_score ASC) AS rn
    FROM steel_plate_inspections
)
SELECT
    sample_id,
    fault_type,
    steel_type,
    Steel_Plate_Thickness,
    Pixels_Areas,
    anomaly_label,
    anomaly_score
FROM ranked_anomalies
WHERE rn <= 3
ORDER BY fault_type, anomaly_score ASC;
