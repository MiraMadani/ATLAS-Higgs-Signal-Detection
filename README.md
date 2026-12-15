# Higgs Boson Signal Detection Using ATLAS Simulated Data

### A Statistical Analysis and Machine Learning Study

<!-- ================================================= -->
<!-- IMAGE 1: PROJECT COVER                             -->
<!-- Save an ATLAS event display or an original project -->
<!-- illustration as: figures/cover/atlas_event.png     -->
<!-- Uncomment the line below after adding the image.  -->
<!-- ![ATLAS Event Display](figures/cover/atlas_event.png) -->
<!-- ================================================= -->

## Overview

This project investigates the application of statistical analysis and machine learning techniques to the problem of Higgs boson signal detection using simulated data from the ATLAS experiment at CERN.

The primary objective is to develop and evaluate classification models capable of distinguishing Higgs boson signal events from background processes.

Beyond conventional classification metrics, the study explores physics-oriented evaluation, statistical differences between event classes, feature importance, and model interpretability.

The project combines concepts from **Applied Mathematics, Mathematical Statistics, Scientific Computing, and Machine Learning**.

**Project status:** Work in Progress.

---

## Research Objectives

The main research objective is to investigate how machine learning algorithms can identify Higgs boson signal events and how their performance can be evaluated using physics-oriented metrics.

The study focuses on the following research questions:

1. Which physical characteristics differ most significantly between signal and background events?
2. How effectively can different machine learning algorithms distinguish Higgs boson signal events from background processes?
3. Does hyperparameter optimization improve classification performance?
4. Does maximizing ROC-AUC lead to the best physics-oriented signal selection?
5. Which physical features contribute most to model predictions?
6. How does jet multiplicity affect classification performance?
7. How reliable are the obtained results when statistical uncertainty is taken into account?

---

## Dataset

**Source:** ATLAS Collaboration, CERN Open Data Portal.

**Dataset:** ATLAS Higgs Boson Machine Learning Challenge 2014.

- Number of events: 818,238
- Number of columns: 35
- Physical features: 30
- Target variable: Binary classification (`Signal` / `Background`)
- Data type: Simulated particle collision events
- Higgs boson mass in the simulated signal: 125 GeV

### Physics Background

The dataset contains simulated proton-proton collision events involving Higgs boson production followed by its decay into two tau leptons:

\[
H \rightarrow \tau^+\tau^-
\]

The signal events are mixed with background processes that can produce similar experimental signatures.

The background includes processes involving Z bosons, top-quark pairs, and W bosons.

The events are generated using the official ATLAS full-detector simulation, including a virtual model of the detector.

**Important:** This dataset contains simulated events, not directly recorded collision data. The results of this project must therefore be interpreted within the limitations of the simulation.

### Dataset Links

- [Official ATLAS Dataset — CERN Open Data](https://opendata.cern.ch/record/atlas-328)
- [Official Dataset Documentation](https://opendata.cern.ch/record/atlas-329)
- [Dataset DOI: 10.7483/OPENDATA.ATLAS.ZBP2.M5T8](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8)

### Dataset Structure

The dataset contains 30 physical features and five additional columns:

| Column | Description |
|---|---|
| `EventId` | Unique event identifier |
| `Weight` | Physical event weight |
| `Label` | Signal (`s`) or Background (`b`) |
| `KaggleSet` | Original competition partition |
| `KaggleWeight` | Weight normalized within each competition partition |

The physical features describe reconstructed and derived kinematic properties of collision events.

Examples include:

| Feature | Description |
|---|---|
| `DER_mass_MMC` | Estimated mass of the Higgs boson candidate |
| `DER_mass_vis` | Visible invariant mass |
| `PRI_tau_pt` | Transverse momentum of the hadronic tau |
| `PRI_lep_pt` | Transverse momentum of the lepton |
| `PRI_met` | Missing transverse energy |
| `PRI_jet_num` | Number of jets |

### Dataset Partitions

For this study, the original dataset partitions are used as follows:

| KaggleSet | Original purpose | Role in this project | Events |
|---|---|---|---:|
| `t` | Training | Training | 250,000 |
| `b` | Public leaderboard | Validation | 100,000 |
| `v` | Private leaderboard | Final test | 450,000 |
| `u` | Unused | Excluded | 18,238 |

The original partition structure is preserved to prevent random mixing of events between the training, validation, and test subsets.

---

## Methodology

The research is organized into several stages.

### 1. Data Understanding

- Dataset inspection and structural analysis.
- Physical feature identification.
- Target variable analysis.
- Dataset partition examination.
- Event weight investigation.

### 2. Exploratory Data Analysis (EDA)

- Signal and background distribution analysis.
- Physical feature distributions.
- Correlation analysis.
- Jet multiplicity analysis.
- Comparison of kinematic properties.

<!-- IMAGE 2: EDA FEATURE DISTRIBUTIONS -->
<!-- Save as: figures/eda/feature_distributions.png -->
<!-- ![Physical Feature Distributions](figures/eda/feature_distributions.png) -->

<!-- IMAGE 3: CORRELATION HEATMAP -->
<!-- Save as: figures/eda/correlation_heatmap.png -->
<!-- ![Feature Correlation Heatmap](figures/eda/correlation_heatmap.png) -->

<!-- IMAGE 4: JET MULTIPLICITY -->
<!-- Save as: figures/eda/jet_multiplicity.png -->
<!-- ![Jet Multiplicity Analysis](figures/eda/jet_multiplicity.png) -->

### 3. Statistical Analysis

- Descriptive statistics.
- Mann-Whitney U hypothesis testing.
- Kolmogorov-Smirnov tests.
- Multiple hypothesis testing correction using Benjamini-Hochberg.
- Effect size analysis.
- Weighted event analysis.

<!-- IMAGE 5: STATISTICAL EFFECT SIZE -->
<!-- Save as: figures/statistical/effect_size.png -->
<!-- ![Statistical Effect Size Analysis](figures/statistical/effect_size.png) -->

### 4. Data Preprocessing and Feature Engineering

- Physical feature selection.
- Target variable encoding.
- Handling undefined values (`-999`).
- Missing-value indicators.
- Training, validation, and test preparation.
- Event weight preservation.
- Data leakage prevention.

### 5. Baseline Machine Learning

Initial baseline models:

- Dummy Classifier.
- Logistic Regression.

### 6. Advanced Machine Learning

Ensemble learning algorithms:

- Random Forest.
- XGBoost.

The models will be evaluated both before and after hyperparameter optimization.

<!-- IMAGE 6: RANDOM FOREST FEATURE IMPORTANCE -->
<!-- Save as: figures/models/random_forest_importance.png -->
<!-- ![Random Forest Feature Importance](figures/models/random_forest_importance.png) -->

### 7. Physics-Oriented Model Evaluation

The evaluation will include:

- Accuracy.
- Balanced Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Average Precision.
- Approximate Median Significance (AMS).

The AMS metric will be used to investigate the physics-oriented performance of signal selection.

\[
AMS=\sqrt{2\left[
(s+b+10)\ln\left(1+\frac{s}{b+10}\right)-s
\right]}
\]

<!-- IMAGE 7: ROC CURVE COMPARISON -->
<!-- Save as: figures/models/roc_curve_comparison.png -->
<!-- ![ROC Curve Comparison](figures/models/roc_curve_comparison.png) -->

### 8. Model Optimization and Robustness Studies

Planned experiments:

- Classification threshold optimization.
- ROC-AUC versus AMS optimization.
- Physics-inspired cut-based selection.
- Performance analysis by jet multiplicity.
- Feature ablation study.
- Comparison of optimized models.

### 9. Explainable AI

Model interpretability will be investigated using SHAP.

The analysis will focus on:

- Global feature importance.
- Individual prediction explanations.
- Feature impact on signal classification.
- Relationships between physical variables and model predictions.

<!-- IMAGE 8: SHAP SUMMARY PLOT -->
<!-- Save as: figures/interpretability/shap_summary.png -->
<!-- ![SHAP Summary Plot](figures/interpretability/shap_summary.png) -->

### 10. Statistical Uncertainty Analysis

Bootstrap resampling will be used to investigate the uncertainty of selected model performance estimates.

The analysis will include confidence intervals for relevant evaluation metrics.

---

## Machine Learning Models

The following model families are included in the study:

| Model | Category | Status |
|---|---|---|
| Dummy Classifier | Baseline | Implemented |
| Logistic Regression | Linear Classification | Implemented |
| Random Forest | Bagging Ensemble | In Progress |
| XGBoost | Gradient Boosting | Planned |

---

## Evaluation and Results

The final models will be compared using both conventional machine learning metrics and physics-oriented evaluation criteria.

The final results table will be completed after model optimization and independent test evaluation.

| Model | ROC-AUC | Precision | Recall | F1-score | AMS |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | TBD | TBD | TBD | TBD | TBD |
| Logistic Regression | TBD | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD | TBD |
| Optimized Random Forest | TBD | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD | TBD |
| Optimized XGBoost | TBD | TBD | TBD | TBD | TBD |

No final performance claims are made at the current stage.

<!-- IMAGE 9: FINAL MODEL COMPARISON -->
<!-- Save as: figures/models/model_comparison.png -->
<!-- ![Model Performance Comparison](figures/models/model_comparison.png) -->

---

## Technologies

**Programming Language**
- Python

**Data Analysis**
- Pandas
- NumPy

**Visualization**
- Matplotlib
- Seaborn

**Statistics**
- SciPy
- Statsmodels

**Machine Learning**
- Scikit-learn
- XGBoost

**Model Interpretability**
- SHAP

**Development Environment**
- Google Colab
- Jupyter Notebook
- Git / GitHub

---

## Repository Structure

```text
atlas-higgs-signal-detection/
│
├── README.md
├── LICENSE
├── requirements.txt
│
├── notebooks/
│   └── ATLAS_Higgs_Signal_Detection.ipynb
│
├── data/
│   └── README.md
│
├── figures/
│   ├── cover/
│   ├── eda/
│   ├── statistical/
│   ├── models/
│   └── interpretability/
│
└── reports/
    └── Final_Research_Report.pdf
```

The original dataset is not stored directly in this repository. Please refer to the official CERN Open Data Portal to obtain the data.

---

## Reproducibility

The analysis is developed in Google Colab using Python and standard data science libraries.

To reproduce the experiments:

1. Download the dataset from the [official CERN Open Data record](https://opendata.cern.ch/record/atlas-328).
2. Place the CSV file in your Google Drive.
3. Open the research notebook in Google Colab.
4. Mount Google Drive and update the dataset path if necessary.
5. Execute the notebook sections sequentially.

Example data loading code:

```python
from google.colab import drive
drive.mount('/content/drive')

import pandas as pd
import numpy as np

DATA_PATH = (
    "/content/drive/MyDrive/ATLAS_Higgs_Project/"
    "data/atlas-higgs-challenge-2014-v2.csv"
)

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
```

---

## Scientific References

1. ATLAS Collaboration (2014). *Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014*. CERN Open Data Portal.

   DOI: [10.7483/OPENDATA.ATLAS.ZBP2.M5T8](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8)

2. Adam-Bourdarios, C., Cowan, G., Germain, C., Guyon, I., Kégl, B., Rousseau, D. (2014). *Learning to discover: the Higgs boson machine learning challenge*. CERN Open Data Portal.

   DOI: [10.7483/OPENDATA.ATLAS.MQ5J.GHXA](https://doi.org/10.7483/OPENDATA.ATLAS.MQ5J.GHXA)

3. [ATLAS Higgs Machine Learning Challenge Documentation](https://opendata.cern.ch/docs/atlas-higgs-machine-learning-challenge)

---

## License and Disclaimer

The ATLAS dataset is released under the **Creative Commons CC0 1.0 Universal** license.

The original source code developed for this project is intended to be released under the **MIT License**.

This is an independent research and educational project based on publicly available simulated ATLAS data.

The ATLAS Collaboration and CERN do not endorse this project or its results.

This project is not affiliated with or officially supported by CERN or the ATLAS Collaboration.

---

## Acknowledgements

The author acknowledges the ATLAS Collaboration for providing open access to the simulated dataset and its accompanying scientific documentation through the CERN Open Data Portal.
