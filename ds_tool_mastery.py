"""
Data Science Tool Mastery Project
---------------------------------
Walks through a full analysis of the Breast Cancer Wisconsin (Diagnostic)
dataset using the core Python data science stack:

    NumPy · Pandas · SciPy · Matplotlib · Seaborn · scikit-learn · joblib

Run:  python ds_tool_mastery.py
Outputs go to ./figures, ./outputs and ./models
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, classification_report,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
FIG, OUT, MODELS = Path("figures"), Path("outputs"), Path("models")
sns.set_theme(style="whitegrid", palette="deep")


# ---------------------------------------------------------------- 1. Pandas
def load_data() -> pd.DataFrame:
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    # In the raw data 0 = malignant, 1 = benign; make the label readable
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    return df


def explore(df: pd.DataFrame) -> dict:
    info = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1] - 2),  # minus target + diagnosis
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": df["diagnosis"].value_counts().to_dict(),
    }
    df.describe().T.round(3).to_csv(OUT / "summary_statistics.csv")
    group = df.groupby("diagnosis")[["mean radius", "mean texture",
                                     "mean area", "mean concavity"]].mean().round(3)
    group.to_csv(OUT / "group_means.csv")
    info["group_means"] = group.to_dict()
    return info


# ----------------------------------------------------- 2. NumPy + SciPy stats
def statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    features = [c for c in df.columns if c not in ("target", "diagnosis")]
    mal = df[df["diagnosis"] == "malignant"]
    ben = df[df["diagnosis"] == "benign"]
    rows = []
    for f in features:
        t, p = stats.ttest_ind(mal[f].to_numpy(), ben[f].to_numpy(), equal_var=False)
        # Cohen's d with NumPy
        a, b = mal[f].to_numpy(), ben[f].to_numpy()
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                         / (len(a) + len(b) - 2))
        rows.append({"feature": f, "t_stat": t, "p_value": p,
                     "cohens_d": (a.mean() - b.mean()) / pooled})
    res = pd.DataFrame(rows)
    res["abs_d"] = res["cohens_d"].abs()
    res = res.sort_values("abs_d", ascending=False).drop(columns="abs_d").reset_index(drop=True)
    res.round(4).to_csv(OUT / "ttest_effect_sizes.csv", index=False)
    return res


# ------------------------------------------------ 3. Matplotlib + Seaborn EDA
def make_eda_plots(df: pd.DataFrame, tests: pd.DataFrame) -> None:
    # class balance
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x="diagnosis", order=["benign", "malignant"], ax=ax)
    for c in ax.containers:
        ax.bar_label(c)
    ax.set_title("Class balance")
    fig.tight_layout(); fig.savefig(FIG / "01_class_balance.png", dpi=150); plt.close(fig)

    # distributions of top 4 separating features
    top4 = tests["feature"].head(4).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, f in zip(axes.ravel(), top4):
        sns.histplot(data=df, x=f, hue="diagnosis", kde=True, ax=ax, element="step")
        ax.set_title(f)
    fig.suptitle("Features that separate the two classes best", y=1.01)
    fig.tight_layout(); fig.savefig(FIG / "02_top_feature_distributions.png", dpi=150); plt.close(fig)

    # boxplots
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, f in zip(axes, ["mean radius", "mean concavity", "worst perimeter"]):
        sns.boxplot(data=df, x="diagnosis", y=f, ax=ax)
        ax.set_title(f)
    fig.tight_layout(); fig.savefig(FIG / "03_boxplots.png", dpi=150); plt.close(fig)

    # correlation heatmap of the 10 "mean" features
    mean_cols = [c for c in df.columns if c.startswith("mean ")]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(df[mean_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation between the 'mean' features")
    fig.tight_layout(); fig.savefig(FIG / "04_correlation_heatmap.png", dpi=150); plt.close(fig)

    # pairplot on a handful of features
    pp = sns.pairplot(df, vars=["mean radius", "mean texture", "mean concavity", "mean area"],
                      hue="diagnosis", corner=True, plot_kws={"s": 18, "alpha": 0.7})
    pp.figure.savefig(FIG / "05_pairplot.png", dpi=130); plt.close(pp.figure)


# ---------------------------------------------------------- 4. scikit-learn
def train_and_compare(df: pd.DataFrame):
    X = df.drop(columns=["target", "diagnosis"])
    y = df["target"]  # 1 = benign, 0 = malignant
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "SVM (RBF)": SVC(probability=True, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, clf in models.items():
        pipe = Pipeline([("scale", StandardScaler()), ("clf", clf)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "cv_accuracy_mean": cv_scores.mean(),
            "cv_accuracy_std": cv_scores.std(),
            "test_accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        })
        fitted[name] = pipe
    results = pd.DataFrame(rows).sort_values("cv_accuracy_mean", ascending=False)
    results.round(4).to_csv(OUT / "model_comparison.csv", index=False)

    # bar chart of comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    melt = results.melt(id_vars="model", value_vars=["test_accuracy", "f1", "roc_auc"])
    sns.barplot(data=melt, x="model", y="value", hue="variable", ax=ax)
    ax.set_ylim(0.9, 1.005); ax.set_xlabel(""); ax.set_ylabel("score")
    ax.set_title("Model comparison on the held-out test set")
    plt.setp(ax.get_xticklabels(), rotation=12)
    fig.tight_layout(); fig.savefig(FIG / "06_model_comparison.png", dpi=150); plt.close(fig)
    return X_train, X_test, y_train, y_test, results, fitted, cv


def tune_best(X_train, X_test, y_train, y_test, cv):
    pipe = Pipeline([("scale", StandardScaler()), ("clf", SVC(probability=True, random_state=SEED))])
    grid = {"clf__C": [0.1, 1, 10, 100],
            "clf__gamma": ["scale", 0.001, 0.01, 0.1],
            "clf__kernel": ["rbf", "linear"]}
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, pred, target_names=["malignant", "benign"],
                                   output_dict=True)
    summary = {
        "best_params": gs.best_params_,
        "best_cv_f1": round(gs.best_score_, 4),
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "test_f1": round(f1_score(y_test, pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
        "classification_report": report,
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["malignant", "benign"],
                                            cmap="Blues", ax=axes[0])
    axes[0].set_title("Confusion matrix (tuned SVM)")
    RocCurveDisplay.from_predictions(y_test, proba, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title("ROC curve")
    fig.tight_layout(); fig.savefig(FIG / "07_confusion_roc.png", dpi=150); plt.close(fig)
    joblib.dump(best, MODELS / "svm_breast_cancer.joblib")
    return summary, best


def feature_importance(X_train, y_train, feature_names):
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X_train, y_train)
    imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
    imp.round(4).to_csv(OUT / "feature_importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.head(10).iloc[::-1].plot.barh(ax=ax, color=sns.color_palette("deep")[0])
    ax.set_title("Top 10 features (Random Forest importance)")
    fig.tight_layout(); fig.savefig(FIG / "08_feature_importance.png", dpi=150); plt.close(fig)
    return imp


# --------------------------------------------------------------------- main
def main():
    for d in (FIG, OUT, MODELS):
        d.mkdir(exist_ok=True)
    df = load_data()
    info = explore(df)
    tests = statistical_tests(df)
    make_eda_plots(df, tests)
    X_train, X_test, y_train, y_test, results, fitted, cv = train_and_compare(df)
    tuned, _ = tune_best(X_train, X_test, y_train, y_test, cv)
    imp = feature_importance(X_train, y_train, X_train.columns)

    summary = {"data": info, "tuned_model": tuned,
               "top_features": imp.head(5).round(4).to_dict(),
               "top_tests": tests.head(5).round(4).to_dict(orient="records"),
               "comparison": results.round(4).to_dict(orient="records")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
