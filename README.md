# ATLAS Higgs Signal Detection using Machine Learning



<h3 align="center">
  Machine Learning and Statistical Analysis of Higgs Boson Events
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikitlearn" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-Classification-green" alt="XGBoost">
  <img src="https://img.shields.io/badge/SHAP-Explainability-purple" alt="SHAP">
  <img src="https://img.shields.io/badge/CERN-ATLAS-red" alt="CERN ATLAS">
</p>

---

## 1. Project Overview

This project investigates the application of statistical analysis and machine learning techniques to Higgs boson signal detection using simulated particle collision data from the ATLAS experiment at CERN.

The main objective is to develop and evaluate classification models capable of distinguishing Higgs boson signal events from background events.

The research focuses on the Higgs boson production process followed by its decay into two tau leptons:

**H → ττ**

The project combines exploratory data analysis, statistical hypothesis testing, ensemble learning, physics-oriented optimization and model interpretability.

## 2. Research Objectives

The main research questions are:

- What statistical differences exist between Higgs boson signal and background events?
- Which physical features provide the strongest discrimination?
- How effectively can machine learning distinguish signal from background?
- How do Random Forest and XGBoost compare?
- Can classification thresholds be optimized using Approximate Median Significance (AMS)?
- How does jet multiplicity influence classification performance?
- How much predictive information is contained in derived and primary physical features?
- How reliable are the observed model performance estimates?

## 3. Dataset

**Dataset:** ATLAS Higgs Boson Machine Learning Challenge 2014

**Source:** ATLAS Collaboration, CERN Open Data.

The dataset contains simulated particle collision events generated using the ATLAS detector simulation.

### Dataset characteristics

| Property | Value |
|---|---:|
| Total events | 818,238 |
| Total columns | 35 |
| Physical features | 30 |
| Training partition | 250,000 |
| Validation partition | 100,000 |
| Independent test partition | 450,000 |
| Additional partition | 18,238 |

The classification target consists of two classes:

- `s` — Higgs boson signal
- `b` — Background processes

The original dataset includes physical event weights and normalized Kaggle weights, which are used for physics-oriented evaluation.

## 4. Technologies and Libraries

| Technology | Application |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical hypothesis testing |
| Statsmodels | Multiple testing correction |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Gradient boosting |
| SHAP | Model interpretability |

## 5. Exploratory Data Analysis

Exploratory Data Analysis was performed on the original training partition containing 250,000 events.

The analysis includes:

- Signal and background class distributions.
- Physical feature distributions.
- Jet multiplicity analysis.
- Feature correlation analysis.
- Descriptive statistics.
- Comparison of physical variables between signal and background events.

The analysis revealed differences in several kinematic variables, including transverse momentum and reconstructed mass-related features.

## 6. Statistical Analysis

Statistical hypothesis testing was used to investigate differences between signal and background distributions.

The methods included:

- Mann–Whitney U test.
- Kolmogorov–Smirnov test.
- Weighted statistical analysis.
- Effect size analysis.
- Multiple hypothesis testing correction.

All eight investigated physical features demonstrated statistically significant distributional differences between the two event classes.

Statistical significance was considered separately from predictive importance.

## 7. Data Preprocessing and Feature Engineering

The original dataset contains 30 physical features and 5 auxiliary columns.

The following auxiliary variables were excluded from model inputs:

- `EventId`
- `Weight`
- `Label`
- `KaggleSet`
- `KaggleWeight`

The preprocessing workflow includes:

- Physical feature selection.
- Handling undefined values represented by `-999`.
- Missing-value indicators.
- Median imputation.
- Feature standardization for Logistic Regression.
- Target encoding.
- Preservation of event weights.
- Separate training, validation and independent test partitions.

The original dataset partitions were preserved throughout the experiments.

## 8. Machine Learning Models

Several classification models were implemented and compared.

### Baseline Models

**Dummy Classifier**

Used as a reference model to establish baseline classification performance.

**Logistic Regression**

Implemented as the first feature-based classification model using median imputation, missing-value indicators and feature standardization.

### Ensemble Models

**Random Forest**

Used to investigate nonlinear relationships between physical variables and signal classification.

**XGBoost**

Used as an advanced gradient boosting classifier to improve signal-background discrimination.

### Hyperparameter Optimization

RandomizedSearchCV was used to investigate improved configurations for Random Forest and XGBoost.

Stratified cross-validation was performed using training subsets, after which selected configurations were retrained on the complete training partition.

The validation partition was used for model comparison.

## 9. Physics-Oriented Threshold Optimization

Conventional binary classification commonly uses a probability threshold of 0.5.

However, in high-energy physics, classification performance can also be evaluated through the statistical significance of selected signal events.

This project investigates threshold optimization using Approximate Median Significance (AMS).

The objective is to identify a classification threshold that maximizes the weighted signal significance on the validation dataset.

The optimized threshold is then kept fixed for independent test evaluation.

The AMS calculation uses weighted signal and background yields with a regularization parameter of 10.

## 10. Jet Multiplicity Analysis

The influence of reconstructed jet multiplicity on XGBoost classification performance was investigated.

Events were analyzed across the following categories:

- 0 jets
- 1 jet
- 2 jets
- 3 or more jets

### Key findings

The two-jet category achieved the highest validation performance:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.9285 |
| Average Precision | 0.9307 |
| Recall | 0.6644 |
| F1-score | 0.7749 |

These results indicate that classification performance varies across different event topologies.

## 11. Feature Ablation Study

Feature ablation was performed to investigate the contribution of different groups of physical variables.

Four configurations were evaluated using the same XGBoost architecture and hyperparameter configuration.

| Feature configuration | Number of features | ROC-AUC |
|---|---:|---:|
| All physical features | 30 | 0.9056 |
| DER features | 13 | 0.9003 |
| PRI features | 17 | 0.8213 |
| Without jet-related features | As defined in the experiment | Evaluated in notebook |

### Key finding

The DER-only configuration achieved a ROC-AUC of 0.9003 using only 13 features.

This indicates that derived kinematic variables retain a substantial proportion of the discriminative information available in the complete feature set.

## 12. Model Explainability — SHAP

SHAP (SHapley Additive exPlanations) was used to investigate how physical features influence XGBoost predictions.

The explainability analysis includes:

- Global feature importance.
- SHAP summary analysis.
- Feature dependence plots.
- Individual prediction explanations.

### SHAP Summary Plot

This visualization shows how individual feature values influence model predictions across the analyzed events.

![SHAP Beeswarm Plot](results/shap_beeswarm.png)

### Global Feature Importance

The global importance analysis summarizes the contribution of physical features to model predictions.

![SHAP Global Importance](results/shap_global_importance.png)

### Feature Dependence Analysis

The following plots investigate relationships between selected physical variables and their SHAP contributions.

**DER_mass_MMC**

![DER mass MMC](results/dependence_DER_mass_MMC.png)

**DER_mass_transverse_met_lep**

![Transverse Mass](results/dependence_DER_mass_transverse_met_lep.png)

**PRI_tau_pt**

![Tau Transverse Momentum](results/dependence_PRI_tau_pt.png)

The analysis demonstrates nonlinear relationships between physical measurements and model predictions.

## 13. Statistical Uncertainty Analysis

Bootstrap resampling was used to investigate the reliability of validation performance estimates.

The analysis included:

- 500 stratified bootstrap iterations.
- 95% percentile confidence intervals.
- ROC-AUC uncertainty estimation.
- Average Precision uncertainty estimation.
- Paired comparison of Random Forest and XGBoost.

### Results

| Model | Mean ROC-AUC |
|---|---:|
| Random Forest | 0.90542 |
| XGBoost | 0.90560 |

The paired ROC-AUC difference was 0.00018.

The bootstrap confidence interval did not establish a statistically distinguishable ROC-AUC advantage for either model.

This demonstrates the importance of evaluating statistical uncertainty rather than relying exclusively on individual performance estimates.

## 14. Final Independent Test Evaluation

The final evaluation was performed on the original independent test partition (`KaggleSet = 'v'`), containing 450,000 events.

This partition was not used for model training, hyperparameter optimization or validation-based threshold selection.

All classification thresholds were selected using validation data and kept fixed during final test evaluation.

### Final XGBoost Results

| Metric | Result |
|---|---:|
| ROC-AUC | **0.91100** |
| Average Precision | **0.85301** |
| AMS | **3.54261** |
| Weighted Signal Efficiency | **34.71%** |
| Weighted Background Rejection | **98.90%** |

### Model Comparison

The independent test evaluation included:

- Dummy Classifier
- Logistic Regression
- Random Forest
- Optimized Random Forest
- XGBoost
- Optimized XGBoost

The baseline XGBoost model achieved the strongest overall performance among the evaluated candidates.

An important observation is that the hyperparameter-tuned XGBoost model did not outperform the baseline XGBoost model on the independent test dataset.

This highlights that hyperparameter optimization does not necessarily improve generalization performance.

## 15. Research Conclusions

The research demonstrates the effectiveness of machine learning methods for distinguishing simulated Higgs boson signal events from background processes.

The main findings are:

1. Statistical tests identified significant distributional differences between signal and background events.
2. Ensemble models demonstrated strong classification performance.
3. XGBoost achieved the strongest overall independent test performance among the evaluated models.
4. The two-jet category achieved the highest validation ROC-AUC.
5. Derived kinematic features retained substantial predictive information.
6. SHAP analysis provided insight into the physical variables influencing model predictions.
7. Bootstrap analysis demonstrated the importance of statistical uncertainty estimation.
8. AMS-based threshold selection provided a physics-oriented evaluation criterion.

## 16. Repository Structure

```text
ATLAS-Higgs-Signal-Detection/
│
├── README.md
│
├── notebook/ATLAS_Higgs_ML_Research.ipynb
│
└── results/
    │
    ├── dependence_DER_mass_MMC.png
    ├── dependence_DER_mass_transverse_met_lep.png
    ├── dependence_PRI_tau_pt.png
    │
    ├── final_test_comparison.csv
    ├── model_comparison.csv
    │
    ├── shap_beeswarm.png
    └── shap_global_importance.png
```

The original dataset is not included in this repository.

## 17. Installation and Usage

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ATLAS-Higgs-Signal-Detection.git
```

Navigate to the project directory:

```bash
cd ATLAS-Higgs-Signal-Detection
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost shap statsmodels
```

Open the notebook:

```bash
jupyter notebook ATLAS_Higgs_ML_Research.ipynb
```

The notebook was developed using Google Colab and Google Drive.

Before running it, download the original dataset and update the data path in the data-loading section.

## 18. Limitations

- The analysis uses simulated events rather than directly recorded collision data.
- The results depend on the selected dataset partitions and simulation.
- Bootstrap uncertainty estimates are conditional on the trained models.
- The study does not include systematic uncertainties associated with the simulated physics processes.
- Classification performance does not independently establish a physical discovery.

## 19. References
<a href="https://opendata.cern.ch/record/328">ATLAS Collaboration — CERN Open Data</a>

<a href="https://www.kaggle.com/c/higgs-boson">ATLAS Higgs Boson Machine Learning Challenge 2014</a>

<a href="https://sklearn.org/stable/getting_started.html">Scikit-learn Documentation</a>

<a href="https://xgboost.readthedocs.io/en/stable/">XGBoost Documentation</a>

<a href="https://shap.readthedocs.io/en/latest/">SHAP Documentation</a>




---

<p align="center">
  <b>ATLAS · CERN · Machine Learning · Particle Physics</b>
</p>
