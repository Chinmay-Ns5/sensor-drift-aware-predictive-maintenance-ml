# Sensor Drift--Aware Predictive Maintenance System

## Overview

This project implements an **end-to-end predictive maintenance system**
using **classical machine learning** on multivariate time-series sensor
data from the **NASA C-MAPSS (FD001)** dataset.

The system predicts **engine failure risk**, ranks engines across a
fleet, detects **sensor drift**, provides **interpretable
explanations**, and supports **deployment-ready inference** through a
standalone Python script.

The emphasis of this project is on: - Correct temporal validation -
Robust feature engineering - Interpretability and monitoring - Realistic
deployment behavior

------------------------------------------------------------------------

## Problem Statement

Given sensor readings collected over time from multiple engines, the
objective is to:

-   Predict whether an engine is likely to fail within a predefined
    horizon
-   Prioritize engines based on **relative risk**
-   Ensure predictions remain reliable under **sensor drift**
-   Provide **interpretable and actionable outputs**

------------------------------------------------------------------------

## End-to-End Workflow

    Raw Sensor Data (C-MAPSS)
            │
            ▼
    Preprocessing
    - Remove constant / near-constant sensors
    - Preserve engine-wise temporal order
            │
            ▼
    Feature Engineering
    - Rolling mean (local behavior)
    - Rolling standard deviation (instability)
    - Trend (rate of degradation)
            │
            ▼
    Label Construction
    - Compute Remaining Useful Life (RUL)
    - Convert RUL to failure labels
            │
            ▼
    Validation Strategy
    - Engine-aware temporal split
    - Prevents future data leakage
            │
            ▼
    Model Training
    - Logistic Regression (baseline)
    - Random Forest
    - Gradient Boosting (selected model)
            │
            ▼
    Cost-Sensitive Decision Logic
    - Asymmetric FN / FP costs
    - Threshold tuning
            │
            ▼
    Interpretability & Monitoring
    - SHAP explanations
    - Sensor drift detection (PSI, KS test)
            │
            ▼
    Deployment
    - Serialized model artifacts
    - Standalone CLI inference tool
    - Fleet-level risk ranking

------------------------------------------------------------------------

## Dataset Description

**NASA C-MAPSS FD001**

-   `train_FD001.txt`\
    Full run-to-failure sensor data.\
    Used for feature engineering, training, validation,
    interpretability, and drift analysis.

-   `test_FD001.txt`\
    Truncated sensor streams (engines not yet failed).\
    Used **only for deployment-style inference**.

-   `RUL_FD001.txt`\
    Ground-truth RUL for benchmarking (not used during inference).

> Test data is never used during training, ensuring zero data leakage.

------------------------------------------------------------------------

## Feature Engineering

Raw sensor values are transformed into degradation-aware features:

-   **Rolling Mean** -- smooth operational behavior\
-   **Rolling Standard Deviation** -- instability growth\
-   **Trend (difference over window)** -- degradation rate

All features are computed **per engine**, preserving temporal integrity.

------------------------------------------------------------------------

## Model Training & Validation

-   Failure labels are derived from Remaining Useful Life (RUL)
-   Class imbalance is handled explicitly
-   Random train--test splits are avoided
-   Validation uses an **engine-aware temporal split**

### Models Evaluated

-   Logistic Regression (interpretable baseline)
-   Random Forest (nonlinear, robust)
-   Gradient Boosting (**final selected model**)

------------------------------------------------------------------------

## Cost-Sensitive Learning

Rather than using a default probability threshold, the system:

-   Defines asymmetric costs (missed failures \> false alarms)
-   Tunes decision thresholds to minimize operational risk
-   Outputs interpretable **risk categories**

------------------------------------------------------------------------

## Interpretability

The system uses **SHAP** to provide:

-   Global explanations (which features drive predictions)
-   Local explanations (why a specific engine is flagged)

This improves trust and diagnosability in maintenance decisions.

------------------------------------------------------------------------

## Sensor Drift Detection

Sensor drift is monitored using:

-   **Population Stability Index (PSI)** -- magnitude of distribution
    shift
-   **Kolmogorov--Smirnov (KS) test** -- statistical significance

Drift analysis distinguishes: - Expected degradation-related drift -
Potential harmful data drift requiring retraining

------------------------------------------------------------------------

## Deployment & Inference

The trained model and feature schema are serialized and loaded by a
**standalone inference script**.

### Inference Capabilities

-   Predict failure risk for a single engine
-   Predict and rank risk across a range of engines
-   Fleet-level risk prioritization
-   Human-readable risk categories
-   Uncertainty-aware predictions

------------------------------------------------------------------------

## Project Structure

    artifacts/            # Saved model and feature schema
    CMAPSSData/           # NASA C-MAPSS dataset
    analysis.ipynb        # Training, evaluation, analysis
    main.py               # Deployment-ready inference script
    README.md             # Project documentation

------------------------------------------------------------------------

## How to Run

``` bash
python main.py
```

Follow the CLI prompts to: - Predict risk for a single engine - Predict
and rank risk across a fleet

------------------------------------------------------------------------

## Example Output

    Engine ID | Failure Risk | Risk Rank | Risk Category | Status
    -------------------------------------------------------------
    3         | 0.0533       | 1         | LOW RISK      | OK
    5         | 0.0062       | 2         | LOW RISK      | OK
    8         | 0.0061       | 3         | LOW RISK      | OK

This reflects realistic deployment behavior where most engines are
healthy, but relative risk is still prioritized.

------------------------------------------------------------------------

## Key Takeaways

-   Emphasis on **ML correctness and system design**
-   Temporal validation to prevent data leakage
-   Classical ML chosen for robustness and interpretability
-   Deployment-ready and monitoring-aware pipeline

------------------------------------------------------------------------
