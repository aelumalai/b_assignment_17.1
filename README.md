# Berkeley Assignment 17.1 — Comparing Classifiers

**Practical Application III: Comparing Classifiers**  
UC Berkeley Professional Certificate in Machine Learning and Artificial Intelligence

## Overview

This project compares the performance of four machine learning classifiers on the Bank Marketing dataset:

- **Logistic Regression**
- **K Nearest Neighbor (KNN)**
- **Decision Tree**
- **Support Vector Machine (SVM)**

The goal is to predict whether a bank client will subscribe to a term deposit based on marketing campaign data.

## Files

| File | Description |
|------|-------------|
| `prompt_XVII_1.ipynb` | Main Jupyter notebook with full analysis |
| `bank-additional.csv` | Bank Marketing dataset (semicolon-delimited) |

## How to Run

```bash
pip install scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook prompt_XVII_1.ipynb
```

## Key Results

- **Baseline accuracy** (most-frequent class): ~81.7%
- All four classifiers improve significantly over baseline after hyperparameter tuning
- **Decision Tree** (tuned with `max_depth=3`, `criterion=entropy`) achieves the best ROC AUC after tuning
- **Logistic Regression** is recommended for production: fast, interpretable, robust

## Dataset

The [Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) comes from a Portuguese banking institution. It records the outcome of direct phone-call marketing campaigns for term deposit subscriptions.

**Target variable:** `y` — has the client subscribed to a term deposit? (yes/no)

