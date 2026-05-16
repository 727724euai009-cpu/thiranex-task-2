# Predictive Modeling Using Machine Learning

**Task 2 - Data Science Internship @ Thiranex**

## Overview
This project implements supervised machine learning models to classify Iris flowers into three species (Setosa, Versicolor, Virginica) based on sepal and petal measurements.

## Models Used
- **Decision Tree Classifier** (max_depth=4)
- **Random Forest Classifier** (100 estimators, max_depth=4)
- **Logistic Regression**

## Results
| Model | Test Accuracy |
|-------|-------------|
| Decision Tree | ~0.9778 |
| Random Forest | ~0.9778 |
| Logistic Regression | ~0.9778 |

## Files
- `predictive_modeling.py` — Main script (loads data, trains models, evaluates)
- `distributions.png` — Feature distribution histograms
- `correlation_heatmap.png` — Feature correlation matrix
- `confusion_matrices.png` — Confusion matrices for all models
- `roc_curves.png` — ROC curves (One-vs-Rest)
- `decision_tree.png` — Visualized decision tree structure
- `feature_importance.png` — Random Forest feature importance

## How to Run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
python predictive_modeling.py
```
