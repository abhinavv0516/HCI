import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, ConfusionMatrixDisplay

# Ensure src module can be found
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.preprocessing.validated_pipeline import load_and_validate_data

def set_style():
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams['figure.dpi'] = 300
    plt.rcParams['savefig.dpi'] = 300

def generate_figures():
    set_style()
    output_dir = "paper_assets/figures/"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load Data
    X, y = load_and_validate_data("wavesMODEL/features_epoched.csv")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # 1. Class Distribution
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(x=y, palette="Set2")
    ax.set_xticklabels(['Inactive (0)', 'Active (1)'])
    plt.title("Heuristic Class Distribution", pad=15)
    plt.ylabel("Sample Count")
    plt.tight_layout()
    plt.savefig(f"{output_dir}class_distribution.png")
    plt.close()
    
    # 2. Confusion Matrix
    y_pred = rf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Inactive', 'Active'])
    disp.plot(cmap="Blues", ax=plt.gca(), colorbar=False)
    plt.title("Random Forest Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{output_dir}confusion_matrix.png")
    plt.close()
    
    # 3. ROC Curves (using RF and a dummy LR for comparison here)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    
    lr = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000, random_state=42))])
    lr.fit(X_train, y_train)
    
    rf_prob = rf.predict_proba(X_test)[:, 1]
    lr_prob = lr.predict_proba(X_test)[:, 1]
    
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_prob)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_prob)
    
    plt.figure(figsize=(6, 6))
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {roc_auc_score(y_test, rf_prob):.3f})", color='darkorange', lw=2)
    plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {roc_auc_score(y_test, lr_prob):.3f})", color='navy', lw=2)
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{output_dir}roc_curves.png")
    plt.close()
    
    # 4. Feature Importance
    importances = rf.feature_importances_
    indices = np.argsort(importances)
    plt.figure(figsize=(8, 6))
    plt.barh(range(len(indices)), importances[indices], color='teal', align='center')
    plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
    plt.xlabel('Gini Importance')
    plt.title('Random Forest Feature Importance (13 Continuous Features)')
    plt.tight_layout()
    plt.savefig(f"{output_dir}feature_importance.png")
    plt.close()
    
    # 5. Ablation Study Chart
    df_abl = pd.read_csv("results/ablation_results.csv")
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x='Feature_Set', y='Accuracy_mean', data=df_abl, palette='viridis')
    plt.ylim(0.8, 1.05)
    plt.title("Ablation Study: Feature Set Accuracy")
    plt.ylabel("5-Fold CV Mean Accuracy")
    plt.xticks(rotation=15)
    # Add values on top
    for i, v in enumerate(df_abl['Accuracy_mean']):
        ax.text(i, v + 0.01, f"{v*100:.2f}%", ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}ablation_study.png")
    plt.close()
    
    # 6. CV Comparison
    df_cv = pd.read_csv("results/model_comparison.csv")
    plt.figure(figsize=(9, 5))
    ax = sns.barplot(x='Model', y='Accuracy_mean', data=df_cv, palette='magma')
    plt.ylim(0.95, 1.01)
    plt.title("Model Comparison: 5-Fold Cross-Validation Accuracy")
    plt.ylabel("Mean Accuracy")
    plt.xticks(rotation=15)
    for i, v in enumerate(df_cv['Accuracy_mean']):
        ax.text(i, v + 0.002, f"{v*100:.2f}%", ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}cv_comparison.png")
    plt.close()

    print("Successfully generated all 300 DPI publication-quality figures.")

if __name__ == "__main__":
    generate_figures()
