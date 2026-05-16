"""
Predictive Modeling Using Machine Learning
Task 2 - Thiranex Data Science Internship
=============================================
Dataset: Iris Flower Classification
Models: Decision Tree, Random Forest, Logistic Regression
Evaluation: Accuracy, Confusion Matrix, ROC Curves, Classification Report
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD & EXPLORE DATA
# ============================================================
print("=" * 60)
print("IRIS FLOWER CLASSIFICATION - PREDICTIVE MODELING")
print("=" * 60)

iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df['species'] = pd.Categorical.from_codes(y, target_names)

print(f"\nDataset shape: {X.shape}")
print(f"Features: {feature_names}")
print(f"Target classes: {target_names}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nData Summary:")
print(df.describe())
print(f"\nClass distribution:")
print(df['species'].value_counts())

# ============================================================
# 2. VISUALIZE DATA
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Iris Dataset - Exploratory Visualization', fontsize=16)

# Pairwise scatter
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
for i, (ax, feat) in enumerate(zip(axes.flatten()[:4], feature_names)):
    for cls, color, label in zip(range(3), colors, target_names):
        subset = df[df['species'] == label]
        ax.hist(subset[feat], alpha=0.6, color=color, label=label, bins=12)
    ax.set_title(f'Distribution of {feat}', fontsize=11)
    ax.set_xlabel(feat)
    ax.set_ylabel('Frequency')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[✓] Distribution plots saved to distributions.png")

# Correlation heatmap
plt.figure(figsize=(8, 6))
corr = df.drop('species', axis=1).corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Heatmap', fontsize=14)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] Correlation heatmap saved to correlation_heatmap.png")

# ============================================================
# 3. PREPROCESSING & SPLIT
# ============================================================
print("\n" + "=" * 60)
print("MODEL TRAINING & EVALUATION")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

# ============================================================
# 4. TRAIN MODELS
# ============================================================
models = {
    'Decision Tree': DecisionTreeClassifier(
        max_depth=4, random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, max_depth=4, random_state=42
    ),
    'Logistic Regression': LogisticRegression(
        max_iter=200, random_state=42
    ),
}

results = {}
predictions = {}
probabilities = {}

for name, model in models.items():
    print(f"\n--- {name} ---")

    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    print(f"Cross-val accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    # Probability for ROC
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_scaled)
    else:
        y_prob = None
    probabilities[name] = y_prob

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"Test accuracy: {acc:.4f}")

    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

# ============================================================
# 5. CONFUSION MATRICES
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices - Model Comparison', fontsize=14)

for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=target_names)
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'{name}\nAccuracy: {results[name]:.3f}', fontsize=11)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[✓] Confusion matrices saved to confusion_matrices.png")

# ============================================================
# 6. ROC CURVES (One-vs-Rest for multiclass)
# ============================================================
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
n_classes = 3

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('ROC Curves - One-vs-Rest (Multiclass)', fontsize=14)

for idx, (name, ax) in enumerate(zip(probabilities.keys(), axes)):
    if probabilities[name] is not None:
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], probabilities[name][:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=2,
                    label=f'{target_names[i]} (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{name}\nAcc: {results[name]:.3f}', fontsize=11)
        ax.legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] ROC curves saved to roc_curves.png")

# ============================================================
# 7. DECISION TREE VISUALIZATION
# ============================================================
plt.figure(figsize=(16, 10))
plot_tree(
    models['Decision Tree'],
    feature_names=feature_names,
    class_names=list(target_names),
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title('Decision Tree Structure (max_depth=4)', fontsize=14)
plt.tight_layout()
plt.savefig('decision_tree.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] Decision tree visualization saved to decision_tree.png")

# ============================================================
# 8. FEATURE IMPORTANCE (Random Forest)
# ============================================================
rf = models['Random Forest']
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8, 5))
plt.bar(range(len(importances)), importances[indices], color='#4ECDC4')
plt.xticks(range(len(importances)), [feature_names[i] for i in indices])
plt.title('Random Forest - Feature Importance', fontsize=14)
plt.xlabel('Features')
plt.ylabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("[✓] Feature importance chart saved to feature_importance.png")

# ============================================================
# 9. SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
results_df = pd.DataFrame([
    {"Model": name, "Test Accuracy": f"{acc:.4f}"}
    for name, acc in results.items()
])
print(results_df.to_string(index=False))

best_model = max(results, key=results.get)
print(f"\n✓ Best model: {best_model} with accuracy {results[best_model]:.4f}")

print("\n" + "=" * 60)
print("TASK COMPLETE - All visualizations saved as PNG files")
print("=" * 60)
