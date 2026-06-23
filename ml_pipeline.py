import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, f1_score,
                              precision_score, recall_score, accuracy_score)
import shap
import pickle
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid", palette="muted")
PLOT_DIR = "plots"
MODEL_DIR = "models"

print("=" * 60)
print("  BANK CUSTOMER CHURN PREDICTION - ML PIPELINE")
print("=" * 60)

# ─── 1. LOAD DATA ────────────────────────────────────────────
print("\n[1] Loading Data...")
df = pd.read_csv("data/European_Bank.csv")
print(f"    Shape: {df.shape}")
print(f"    Churn Rate: {df['Exited'].mean()*100:.1f}%")

# ─── 2. EDA PLOTS ────────────────────────────────────────────
print("\n[2] Creating EDA Plots...")

# Plot 1: Churn Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Churn Distribution Analysis", fontsize=15, fontweight='bold')

colors_pie = ['#4CAF50', '#F44336']
sizes = df['Exited'].value_counts()
axes[0].pie(sizes, labels=['Retained (0)', 'Churned (1)'],
            autopct='%1.1f%%', colors=colors_pie, startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title("Overall Churn Distribution")

axes[1].bar(['Retained', 'Churned'], sizes.values,
            color=colors_pie, edgecolor='white', linewidth=1.5)
axes[1].set_title("Customer Count")
axes[1].set_ylabel("Number of Customers")
for i, v in enumerate(sizes.values):
    axes[1].text(i, v + 50, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/01_churn_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 01_churn_distribution.png")

# Plot 2: Churn by Geography & Gender
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Churn by Geography & Gender", fontsize=15, fontweight='bold')

geo_churn = df.groupby('Geography')['Exited'].mean() * 100
axes[0].bar(geo_churn.index, geo_churn.values,
            color=['#2196F3', '#FF9800', '#9C27B0'], edgecolor='white')
axes[0].set_title("Churn Rate by Country")
axes[0].set_ylabel("Churn Rate (%)")
for i, v in enumerate(geo_churn.values):
    axes[0].text(i, v + 0.3, f'{v:.1f}%', ha='center', fontweight='bold')

gen_churn = df.groupby('Gender')['Exited'].mean() * 100
axes[1].bar(gen_churn.index, gen_churn.values,
            color=['#E91E63', '#2196F3'], edgecolor='white')
axes[1].set_title("Churn Rate by Gender")
axes[1].set_ylabel("Churn Rate (%)")
for i, v in enumerate(gen_churn.values):
    axes[1].text(i, v + 0.3, f'{v:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/02_churn_geo_gender.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 02_churn_geo_gender.png")

# Plot 3: Age & Balance Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Age & Balance Distribution by Churn", fontsize=15, fontweight='bold')

for label, color in zip([0, 1], ['#4CAF50', '#F44336']):
    subset = df[df['Exited'] == label]['Age']
    axes[0].hist(subset, bins=30, alpha=0.6, color=color,
                 label='Retained' if label == 0 else 'Churned', edgecolor='white')
axes[0].set_title("Age Distribution")
axes[0].set_xlabel("Age")
axes[0].legend()

for label, color in zip([0, 1], ['#4CAF50', '#F44336']):
    subset = df[df['Exited'] == label]['Balance']
    axes[1].hist(subset, bins=30, alpha=0.6, color=color,
                 label='Retained' if label == 0 else 'Churned', edgecolor='white')
axes[1].set_title("Balance Distribution")
axes[1].set_xlabel("Balance")
axes[1].legend()
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/03_age_balance_dist.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 03_age_balance_dist.png")

# Plot 4: Correlation Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance',
            'NumOfProducts', 'HasCrCard', 'IsActiveMember',
            'EstimatedSalary', 'Exited']
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, ax=ax, linewidths=0.5)
ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/04_correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 04_correlation_heatmap.png")

# Plot 5: Products & Active Member
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Products & Activity vs Churn", fontsize=15, fontweight='bold')

prod_churn = df.groupby('NumOfProducts')['Exited'].mean() * 100
axes[0].bar(prod_churn.index.astype(str), prod_churn.values,
            color='#FF9800', edgecolor='white')
axes[0].set_title("Churn Rate by Number of Products")
axes[0].set_xlabel("Number of Products")
axes[0].set_ylabel("Churn Rate (%)")

active_churn = df.groupby('IsActiveMember')['Exited'].mean() * 100
axes[1].bar(['Inactive', 'Active'], active_churn.values,
            color=['#F44336', '#4CAF50'], edgecolor='white')
axes[1].set_title("Churn Rate: Active vs Inactive")
axes[1].set_ylabel("Churn Rate (%)")
for i, v in enumerate(active_churn.values):
    axes[1].text(i, v + 0.3, f'{v:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/05_products_activity.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 05_products_activity.png")

# ─── 3. PREPROCESSING ────────────────────────────────────────
print("\n[3] Preprocessing Data...")
df_ml = df.copy()
df_ml.drop(['Year', 'CustomerId', 'Surname'], axis=1, inplace=True)

# Encode
df_ml = pd.get_dummies(df_ml, columns=['Geography', 'Gender'], drop_first=False)

# Feature Engineering
df_ml['Balance_Salary_Ratio'] = df_ml['Balance'] / (df_ml['EstimatedSalary'] + 1)
df_ml['Age_Tenure_Interaction'] = df_ml['Age'] * df_ml['Tenure']
df_ml['Product_Density'] = df_ml['NumOfProducts'] / (df_ml['Tenure'] + 1)
df_ml['CreditScore_Age_Ratio'] = df_ml['CreditScore'] / df_ml['Age']

X = df_ml.drop('Exited', axis=1)
y = df_ml['Exited']

feature_names = X.columns.tolist()
print(f"    Features: {len(feature_names)}")
print(f"    Feature list: {feature_names}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# Save scaler
with open(f"{MODEL_DIR}/scaler.pkl", 'wb') as f:
    pickle.dump(scaler, f)
with open(f"{MODEL_DIR}/feature_names.pkl", 'wb') as f:
    pickle.dump(feature_names, f)

# ─── 4. TRAIN MODELS ─────────────────────────────────────────
print("\n[4] Training Models...")
results = {}

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'Decision Tree':       DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
    'XGBoost':             XGBClassifier(n_estimators=100, random_state=42,
                                          scale_pos_weight=4, eval_metric='logloss'),
}

for name, model in models.items():
    if name in ['Logistic Regression', 'Decision Tree']:
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        y_prob = model.predict_proba(X_test_sc)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    results[name] = {
        'model': model,
        'accuracy':  round(accuracy_score(y_test, y_pred) * 100, 2),
        'precision': round(precision_score(y_test, y_pred) * 100, 2),
        'recall':    round(recall_score(y_test, y_pred) * 100, 2),
        'f1':        round(f1_score(y_test, y_pred) * 100, 2),
        'roc_auc':   round(roc_auc_score(y_test, y_prob) * 100, 2),
        'y_pred':    y_pred,
        'y_prob':    y_prob,
    }
    print(f"    {name:22s} | Acc: {results[name]['accuracy']}% | F1: {results[name]['f1']}% | AUC: {results[name]['roc_auc']}%")

# ─── 5. MODEL COMPARISON PLOT ────────────────────────────────
print("\n[5] Creating Model Comparison Plot...")
model_names = list(results.keys())
metrics_plot = {
    'Accuracy':  [results[m]['accuracy']  for m in model_names],
    'F1-Score':  [results[m]['f1']        for m in model_names],
    'ROC-AUC':   [results[m]['roc_auc']   for m in model_names],
    'Recall':    [results[m]['recall']    for m in model_names],
}

x = np.arange(len(model_names))
width = 0.2
fig, ax = plt.subplots(figsize=(14, 6))
colors_bar = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']
for i, (metric, vals) in enumerate(metrics_plot.items()):
    bars = ax.bar(x + i * width, vals, width, label=metric,
                  color=colors_bar[i], edgecolor='white', alpha=0.85)

ax.set_title("Model Comparison — All Metrics", fontsize=15, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels([m.replace(' ', '\n') for m in model_names], fontsize=9)
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 110)
ax.legend(loc='upper right')
ax.axhline(y=85, color='red', linestyle='--', alpha=0.4, label='85% target')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/06_model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 06_model_comparison.png")

# ─── 6. ROC CURVES ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
roc_colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']
for (name, res), color in zip(results.items(), roc_colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, color=color, lw=2,
            label=f"{name} (AUC={res['roc_auc']}%)")
ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
ax.fill_between([0, 1], [0, 1], alpha=0.05, color='grey')
ax.set_title("ROC Curves — All Models", fontsize=15, fontweight='bold')
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/07_roc_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 07_roc_curves.png")

# ─── 7. BEST MODEL — XGBoost ─────────────────────────────────
print("\n[6] Best Model Analysis (XGBoost)...")
best_model = results['XGBoost']['model']

# Confusion Matrix
cm = confusion_matrix(y_test, results['XGBoost']['y_pred'])
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Retained', 'Churned'],
            yticklabels=['Retained', 'Churned'],
            linewidths=1, linecolor='white', ax=ax)
ax.set_title("XGBoost — Confusion Matrix", fontsize=14, fontweight='bold')
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/08_confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 08_confusion_matrix.png")

# Feature Importance
feat_imp = pd.Series(best_model.feature_importances_, index=feature_names).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 8))
colors_feat = ['#F44336' if v >= feat_imp.quantile(0.75) else '#2196F3' for v in feat_imp.values]
feat_imp.plot(kind='barh', ax=ax, color=colors_feat, edgecolor='white')
ax.set_title("XGBoost — Feature Importance", fontsize=14, fontweight='bold')
ax.set_xlabel("Importance Score")
ax.axvline(x=feat_imp.mean(), color='orange', linestyle='--', label='Mean')
ax.legend()
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/09_feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 09_feature_importance.png")

# ─── 8. SHAP ─────────────────────────────────────────────────
print("\n[7] SHAP Analysis...")
explainer = shap.TreeExplainer(best_model)
X_test_sample = X_test.iloc[:200]
shap_values = explainer.shap_values(X_test_sample)

fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(shap_values, X_test_sample,
                  feature_names=feature_names,
                  plot_type="bar", show=False)
plt.title("SHAP Feature Importance", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/10_shap_importance.png", dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_sample,
                  feature_names=feature_names, show=False)
plt.title("SHAP Summary Plot", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/11_shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: 10_shap_importance.png, 11_shap_summary.png")

# ─── 9. SAVE BEST MODEL ──────────────────────────────────────
with open(f"{MODEL_DIR}/xgboost_model.pkl", 'wb') as f:
    pickle.dump(best_model, f)
print(f"\n[8] Model saved: {MODEL_DIR}/xgboost_model.pkl")

# ─── 10. PRINT FINAL RESULTS ─────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL MODEL RESULTS SUMMARY")
print("=" * 60)
for name, res in results.items():
    print(f"\n  {name}")
    print(f"    Accuracy  : {res['accuracy']}%")
    print(f"    Precision : {res['precision']}%")
    print(f"    Recall    : {res['recall']}%")
    print(f"    F1-Score  : {res['f1']}%")
    print(f"    ROC-AUC   : {res['roc_auc']}%")

# Save results to file for report
import json
results_save = {k: {m: v for m, v in res.items()
                    if m not in ['model', 'y_pred', 'y_prob']}
               for k, res in results.items()}
with open(f"{MODEL_DIR}/results.json", 'w') as f:
    json.dump(results_save, f, indent=2)

print("\n  ALL DONE! Plots + Models saved.")
print("=" * 60)
