# Data Science Tool Mastery Project

A hands-on project where I work through one real dataset from start to finish using the core Python data science stack. The goal was not just to call functions but to understand what each tool is actually good for.

**Dataset:** Breast Cancer Wisconsin (Diagnostic), 569 samples, 30 numeric features, bundled with scikit-learn (no download needed).

## Tools used

| Tool | What I used it for |
|------|--------------------|
| Pandas | Loading, cleaning checks, `describe`, `groupby`, saving CSV summaries |
| NumPy | Vectorised stats, Cohen's d effect size, reproducible seeding |
| SciPy | Welch's t-test for every feature, malignant vs benign |
| Matplotlib | Figure layout, saving charts, custom subplots |
| Seaborn | Count plots, histograms with KDE, box plots, heatmap, pair plot |
| scikit-learn | Pipelines, scaling, stratified split, cross-validation, grid search, metrics |
| joblib | Saving the trained model |

## What the script does

1. Loads the data and checks size, missing values, duplicates and class balance
2. Runs a t-test and effect size for each feature
3. Draws 5 exploratory charts
4. Compares 4 models (Logistic Regression, SVM, Random Forest, Gradient Boosting) with 5-fold cross-validation
5. Tunes an SVM with `GridSearchCV`
6. Plots a confusion matrix, ROC curve and feature importance
7. Saves the model and all result tables

## Run it

```bash
pip install -r requirements.txt
python ds_tool_mastery.py
```

Charts land in `figures/`, tables in `outputs/`, the model in `models/`.

## Results (random_state=42)

| Model | CV accuracy | Test accuracy | ROC-AUC |
|-------|-------------|---------------|---------|
| Logistic Regression | 0.978 | 0.982 | 0.995 |
| SVM (RBF) | 0.969 | 0.982 | 0.995 |
| Random Forest | 0.965 | 0.947 | 0.994 |
| Gradient Boosting | 0.952 | 0.956 | 0.991 |

Tuned SVM (linear kernel, C=0.1): test accuracy 0.982, F1 0.986, ROC-AUC 0.994.

## Limits

This is a learning project on a small, clean, well-known dataset. It is not a medical tool and should not be used for diagnosis.
