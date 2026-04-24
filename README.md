# ChurnSage — Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-latest-red)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-latest-brightgreen)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-latest-yellow)](https://catboost.ai/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Real%20World%20Churn-20BEFF?logo=kaggle)](https://www.kaggle.com/)

---

## Overview

Customer churn — the loss of clients or subscribers — is one of the most costly problems across telecoms, SaaS, banking, and streaming services. Predicting churn before it happens enables businesses to intervene with targeted retention strategies before it's too late.

**ChurnSage** is a comprehensive end-to-end ML pipeline built on real-world customer usage data. It covers every stage from raw data ingestion through deep learning experimentation, with a deliberate focus on behavioural churn labelling and engineered time-series features that reflect how customers actually disengage.

---

## Pipeline Stages

| Stage | Description |
|---|---|
| Data Loading | Load and inspect the real-world 90-day usage dataset |
| Churn Labelling | Define churn behaviourally from last-10-day inactivity |
| Feature Engineering | Aggregated, trend-based, weekly, and recency features |
| EDA | Distributions, correlations, outlier detection, class balance |
| Baseline ML | 8 classifiers benchmarked side-by-side |
| Feature Importance | Tree-based and coefficient-based importance plots |
| Ensemble Methods | Stacking, Voting, AdaBoost |
| Deep Learning | MLP (TensorFlow & PyTorch), LSTM, Transformer, Autoencoder |

---

## Dataset

**Source:** [Real World Churn Dataset — Kaggle](https://www.kaggle.com/datasets)

The dataset contains customer-level daily usage records over a 90-day observation window, along with demographic and account features. Each row represents one customer.

| Feature Group | Description |
|---|---|
| `customer_id` | Unique identifier — dropped before modelling |
| `usage_type` | Categorical service/account type — one-hot encoded |
| `day_1` … `day_90` | Daily usage values over the 90-day window |
| `churn` | **Target** — 1 if zero usage in the last 10 days, 0 otherwise |

**Churn definition:** a customer is labelled churned if their total usage over the final 10 days of the observation window is zero — indicating complete disengagement from the service. This is a standard proxy used in telecoms and subscription businesses when explicit churn labels are unavailable.

---

## Feature Engineering

### Aggregated Features
| Feature | Description |
|---|---|
| `avg_usage` | Mean daily usage over 90 days |
| `max_usage` | Peak usage day |
| `min_usage` | Lowest usage day |
| `std_usage` | Usage variability (standard deviation) |

### Trend-Based Features
| Feature | Days | Description |
|---|---|---|
| `early_usage` | 1–30 | Mean usage in the first month |
| `mid_usage` | 31–60 | Mean usage in the middle month |
| `late_usage` | 61–90 | Mean usage in the final month |
| `usage_change` | — | `late_usage − early_usage` — negative = declining engagement |

### Additional Features
- **Weekly averages** — `week_1_usage` … `week_13_usage` (captures weekly seasonality)
- **`days_since_last_use`** — days elapsed since last non-zero usage (direct recency signal)

---

## Models

### Baseline Classifiers (8 models)
All trained with default hyperparameters. Evaluated on Accuracy, Precision, Recall, F1-score, ROC-AUC, and Training Time.

| Model | Type |
|---|---|
| Logistic Regression | Linear |
| Decision Tree | Tree |
| Random Forest | Ensemble — Bagging |
| Gradient Boosting | Ensemble — Boosting |
| XGBoost | Ensemble — Boosting |
| LightGBM | Ensemble — Boosting |
| CatBoost | Ensemble — Boosting |
| K-Nearest Neighbours | Instance-based |

### Ensemble Methods
- Stacking Classifier
- Voting Classifier
- AdaBoost

### Deep Learning
- MLP (TensorFlow/Keras and PyTorch)
- LSTM
- Transformer
- Autoencoder

---

## Evaluation

**Primary metric: ROC-AUC** — preferred over accuracy because it is threshold-independent, robust to class imbalance, and directly interpretable as the probability that a randomly chosen positive is ranked above a randomly chosen negative.

Secondary metrics reported: Accuracy, Precision, Recall, F1-score.

---

## Key Findings

- Trend features (`usage_change`, `late_usage`, `days_since_last_use`) dominate feature importance rankings across all tree-based models.
- Gradient boosting families (XGBoost, LightGBM, CatBoost) consistently outperform simpler classifiers on this tabular churn dataset.
- Behavioural churn labelling from usage patterns is a reliable proxy when explicit churn labels are unavailable.

---

## Installation

```bash
git clone https://github.com/your-username/churnsage.git
cd churnsage
pip install -r requirements.txt
```

### Requirements

```
pandas
numpy
scipy
matplotlib
seaborn
scikit-learn
xgboost
lightgbm
catboost
tensorflow
torch
```

---

## Usage

If running outside Kaggle, update the data path in the loading cell:

```python
df = pd.read_csv('path/to/main.csv')
```

Then run all cells top-to-bottom. Each section is self-contained with explanatory markdown.

---

## Project Structure

```
churnsage/
├── churnsage.ipynb        # Main notebook
├── README.md
└── requirements.txt
```

---

## Potential Next Steps

- Apply SMOTE or class weighting to address churn class imbalance
- Use time-series cross-validation (walk-forward) rather than random splits for sequential models
- Deploy the best model as a real-time scoring API with FastAPI
- Add SHAP explainability to generate per-customer churn reason reports
- Experiment with TabNet — an attention-based architecture purpose-built for tabular data

---

*Built as part of a machine learning project on customer churn prediction.*
