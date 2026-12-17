# ATLAS Higgs Boson Signal Detection using Machine Learning

<p align="center">
  <img src="images/atlas_banner.png" width="100%" alt="ATLAS Higgs Boson Machine Learning Project">
</p>

<h3 align="center">
  Statistical Analysis and Machine Learning for Higgs Boson Signal Classification
</h3>

<p align="center">
  Python · Scikit-learn · XGBoost · SHAP · CERN ATLAS
</p>

---

## Overview

This project investigates the application of statistical analysis and machine learning techniques to the detection of Higgs boson signal events using simulated particle collision data from the ATLAS experiment at CERN.

The primary objective is to develop and evaluate classification models capable of distinguishing Higgs boson signal events from background processes.

The analysis focuses on the Higgs boson decay channel:

**H → ττ (Higgs boson decaying into two tau leptons).**

The project combines exploratory data analysis, statistical hypothesis testing, machine learning, physics-oriented optimization and model interpretability.

## Research Objectives

The main research questions are:

- What statistical differences exist between signal and background events?
- Which physical features contribute most to signal identification?
- How effectively can machine learning distinguish signal from background?
- How do Random Forest and XGBoost compare?
- Can classification thresholds be optimized using Approximate Median Significance (AMS)?
- How does jet multiplicity affect classification performance?
- How reliable are the observed model performance differences?

## Dataset

The project uses the **ATLAS Higgs Boson Machine Learning Challenge 2014** dataset.

**Source:** ATLAS Collaboration, CERN Open Data.

The dataset contains simulated particle collision events generated using the ATLAS detector simulation.

The original dataset includes 35 columns:

- 30 physical features.
- Event identifiers.
- Event weights.
- Target labels.
- Dataset partition information.

The data is divided into:

| Dataset | Number of events |
|---|---:|
| Training | 250,000 |
| Validation | 100,000 |
| Independent Test | 450,000 |

The classification target consists of two classes:

- `s` — Signal
- `b` — Background

The original event weights are preserved for physics-oriented statistical evaluation.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical hypothesis testing |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Gradient boosting classification |
| SHAP | Model interpretability |

## Project Workflow

The research is organized into the following stages:

### 1. Exploratory Data Analysis

- Dataset inspection and validation.
- Signal and background distribution analysis.
- Physical feature distributions.
- Jet multiplicity analysis.
- Feature correlation analysis.
- Statistical comparison between event classes.

<!-- IMAGE 1: EDA overview -->
<p align="center">
  <img src="images/eda_overview.png" width="85%" alt="Exploratory Data Analysis">
</p>

### 2. Statistical Analysis

- Mann–Whitney U tests.
- Kolmogorov–Smirnov tests.
- Weighted statistical analysis.
- Comparison of physical feature distributions.

### 3. Data Preprocessing

- Selection of 30 physical features.
- Exclusion of metadata and target leakage variables.
- Handling undefined values (`-999`).
- Missing-value indicators.
- Target encoding.
- Preservation of event weights.
- Training, validation and test separation.

### 4. Baseline Models

Two baseline classifiers were implemented:

- Dummy Classifier.
- Logistic Regression.

These models establish reference performance for more advanced algorithms.

### 5. Advanced Machine Learning

Two ensemble learning algorithms were investigated:

- Random Forest.
- Extreme Gradient Boosting (XGBoost).

Hyperparameter optimization was performed using RandomizedSearchCV.

<!-- IMAGE 2: Model performance comparison -->
<p align="center">
  <img src="images/model_comparison.png" width="85%" alt="Machine Learning Model Comparison">
</p>

### 6. Physics-Oriented Threshold Optimization

The classification threshold was optimized using Approximate Median Significance (AMS).

The objective was to investigate whether a threshold different from the conventional 0.5 provides better physics-oriented signal selection.

<!-- IMAGE 3: AMS threshold optimization -->
<p align="center">
  <img src="images/ams_optimization.png" width="85%" alt="AMS Threshold Optimization">
</p>

### 7. Jet Multiplicity Analysis

Model performance was investigated across different reconstructed jet multiplicities:

- 0 jets
- 1 jet
- 2 jets
- 3 or more jets

The two-jet category achieved the highest validation ROC-AUC of **0.9285**.

### 8. Feature Ablation Study

Four feature configurations were compared:

- All physical features.
- Primary features (PRI).
- Derived features (DER).
- Features excluding selected jet-related variables.

The DER-only configuration achieved a ROC-AUC of **0.9003** using only 13 features.

### 9. SHAP Explainability

SHAP was used to investigate how physical features influence model predictions.

The analysis includes:

- Global feature importance.
- SHAP summary analysis.
- Feature dependence plots.
- Individual prediction explanations.

<!-- IMAGE 4: SHAP summary plot -->
<p align="center">
  <img src="images/shap_summary.png" width="85%" alt="SHAP Feature Importance">
</p>

### 10. Statistical Uncertainty Analysis

Bootstrap resampling was used to evaluate the reliability of model performance estimates.

The analysis included:

- 500 stratified bootstrap iterations.
- 95% confidence intervals.
- Paired comparison of Random Forest and XGBoost.
- ROC-AUC and Average Precision uncertainty analysis.

### 11. Final Independent Test Evaluation

The final models were evaluated on the independent test partition containing 450,000 events.

The test data was not used for model training, hyperparameter optimization or validation-based threshold selection.

## Final Results

The baseline XGBoost classifier achieved the strongest overall performance among the evaluated candidates on the independent test dataset.

| Metric | XGBoost |
|---|---:|
| ROC-AUC | **0.91100** |
| Average Precision | **0.85301** |
| AMS | **3.54261** |
| Weighted Signal Efficiency | **34.71%** |
| Weighted Background Rejection | **98.90%** |

<!-- IMAGE 5: Final test performance -->
<p align="center">
  <img src="images/final_results.png" width="85%" alt="Final Model Evaluation">
</p>

The results demonstrate that the model achieves strong signal-background discrimination while maintaining high weighted background rejection.

An important observation is that the hyperparameter-tuned XGBoost model did not outperform the baseline XGBoost model on the independent test dataset.

This highlights the importance of independent evaluation and the fact that hyperparameter optimization does not necessarily improve generalization performance.

## Key Findings

- XGBoost achieved the strongest overall independent test performance among the evaluated models.
- The two-jet category demonstrated the highest validation ROC-AUC.
- Derived kinematic variables retained substantial predictive information.
- SHAP analysis revealed nonlinear relationships between physical features and model predictions.
- Bootstrap analysis showed that the validation ROC-AUC difference between Random Forest and XGBoost was not statistically distinguishable from zero.
- Physics-oriented threshold optimization provided an alternative perspective on classification performance.

## Repository Structure

```text
ATLAS-Higgs-ML-Research/
│
├── README.md
│
├── notebooks/
│   └── ATLAS_Higgs_ML_Research.ipynb
│
├── images/
│   ├── atlas_banner.png
│   ├── eda_overview.png
│   ├── model_comparison.png
│   ├── ams_optimization.png
│   ├── shap_summary.png
│   └── final_results.png
│
├── data/
│   └── README.md
│
└── requirements.txt
```

The original dataset is not included in this repository.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ATLAS-Higgs-ML-Research.git
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook using Jupyter:

```bash
jupyter notebook notebooks/ATLAS_Higgs_ML_Research.ipynb
```

The notebook was developed using Google Colab and Google Drive.

Before running the notebook, download the ATLAS dataset and update the dataset path in the data-loading cell.

## Limitations

- The analysis uses simulated events rather than directly recorded collision data.
- The results depend on the selected dataset partitions and simulation.
- Statistical uncertainty estimates are conditional on the trained models.
- The study does not include systematic uncertainties associated with the simulated physics processes.
- Model predictions should not be interpreted as establishing physical causality.

## References

- ATLAS Collaboration — CERN Open Data.
- ATLAS Higgs Boson Machine Learning Challenge 2014.
- Scikit-learn Documentation.
- XGBoost Documentation.
- SHAP Documentation.

---

<p align="center">
  <b>Machine Learning · Particle Physics · Statistical Analysis</b>
</p>
