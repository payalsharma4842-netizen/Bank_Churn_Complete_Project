from reportlab.lib.pagesizes import A4
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable, Image, PageBreak)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
import json, os

W, H = A4
PLOT_DIR = "plots"

doc = SimpleDocTemplate(
    "Churn_Research_Paper.pdf",
    pagesize=A4,
    rightMargin=2.2*cm, leftMargin=2.2*cm,
    topMargin=2*cm, bottomMargin=2*cm
)

styles = getSampleStyleSheet()

def sty(name, **kw):
    return ParagraphStyle(name, parent=styles['Normal'], **kw)

TITLE   = sty('T', fontSize=22, textColor=colors.HexColor('#0d1b6e'),
               fontName='Helvetica-Bold', spaceAfter=6, alignment=1)
SUBTITLE= sty('ST', fontSize=13, textColor=colors.HexColor('#37474f'),
               spaceAfter=4, alignment=1)
H1      = sty('H1', fontSize=14, textColor=colors.white,
               fontName='Helvetica-Bold', spaceAfter=5, spaceBefore=14,
               backColor=colors.HexColor('#1a237e'), leftIndent=-5,
               borderPad=6)
H2      = sty('H2', fontSize=12, textColor=colors.HexColor('#1565c0'),
               fontName='Helvetica-Bold', spaceAfter=4, spaceBefore=10)
BODY    = sty('B', fontSize=10, spaceAfter=5, leading=15)
BULLET  = sty('BL', fontSize=10, leftIndent=20, spaceAfter=3, leading=14)
CODE    = sty('C', fontSize=8.5, fontName='Courier',
               backColor=colors.HexColor('#f5f5f5'),
               leftIndent=12, rightIndent=12,
               spaceAfter=4, spaceBefore=4, leading=13)
CAPTION = sty('CAP', fontSize=9, textColor=colors.grey,
               alignment=1, spaceAfter=8)
ABST    = sty('ABS', fontSize=10, backColor=colors.HexColor('#e8eaf6'),
               leftIndent=15, rightIndent=15,
               spaceAfter=5, leading=15, borderPad=8)

def plot(filename, width=15*cm):
    path = f"{PLOT_DIR}/{filename}"
    if os.path.exists(path):
        return Image(path, width=width, height=width*0.65)
    return Paragraph(f"[Plot: {filename}]", BODY)

story = []

# ══ TITLE PAGE ════════════════════════════════════════════════
story.append(Spacer(1, 1.5*cm))
story.append(Paragraph("RESEARCH PAPER", sty('RP', fontSize=11,
    textColor=colors.grey, alignment=1, spaceAfter=4)))
story.append(Paragraph("Predictive Modeling and Risk Scoring for", TITLE))
story.append(Paragraph("Bank Customer Churn", TITLE))
story.append(Spacer(1, 0.3*cm))
story.append(HRFlowable(width="80%", thickness=2,
    color=colors.HexColor('#1a237e'), hAlign='CENTER'))
story.append(Spacer(1, 0.3*cm))
story.append(Paragraph("Unified Mentor Internship Project", SUBTITLE))
story.append(Paragraph("Dataset: European Central Bank | 10,000 Customers", SUBTITLE))
story.append(Paragraph("June 2025", sty('DT', fontSize=11,
    textColor=colors.grey, alignment=1, spaceAfter=20)))
story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
story.append(Spacer(1, 0.5*cm))

# ══ ABSTRACT ══════════════════════════════════════════════════
story.append(Paragraph("Abstract", H2))
story.append(Paragraph(
    "Customer churn represents one of the most critical challenges facing modern retail banking. "
    "This study develops a comprehensive machine learning framework to predict bank customer churn "
    "using a dataset of 10,000 European bank customers. We implement and compare five models — "
    "Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost — evaluating "
    "them across Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics. "
    "Gradient Boosting achieved the best overall performance with 87.1% accuracy and 86.9% ROC-AUC. "
    "SHAP analysis reveals that Age, Number of Products, and Activity Status are the primary churn drivers. "
    "An interactive Streamlit dashboard enables real-time churn risk scoring for bank staff.",
    ABST))
story.append(Spacer(1, 0.3*cm))

# ══ 1. INTRODUCTION ═══════════════════════════════════════════
story.append(Paragraph("1. Introduction", H1))
story.append(Paragraph(
    "Customer churn — the rate at which customers stop doing business with a company — "
    "directly impacts Customer Lifetime Value (CLV), revenue stability, and long-term "
    "competitiveness of retail banks. Acquiring a new customer costs 5-7x more than "
    "retaining an existing one, making churn prediction a high-priority business problem.",
    BODY))
story.append(Paragraph(
    "Traditional churn analysis explains why churn happened historically, but modern banking "
    "requires proactive identification of customers who are likely to churn in the near future. "
    "This enables targeted retention campaigns, personalized offers, and efficient allocation of "
    "retention budgets.", BODY))

story.append(Paragraph("1.1 Problem Statement", H2))
story.append(Paragraph("Despite having rich customer-level data, banks often lack:", BODY))
for item in [
    "Accurate churn prediction models with explainable outputs",
    "Quantitative churn risk scores for individual customers",
    "Real-time tools for customer-facing staff to assess churn risk",
]:
    story.append(Paragraph(f"• {item}", BULLET))

story.append(Paragraph("As a result, retention actions are reactive, broad, and costly.", BODY))

story.append(Paragraph("1.2 Project Objectives", H2))
story.append(Paragraph("<b>Primary Objectives:</b>", BODY))
for item in [
    "Predict customer churn with high accuracy (target: >85%)",
    "Generate churn probability scores (0-100%) for each customer",
    "Identify key churn drivers using SHAP explainability",
]:
    story.append(Paragraph(f"• {item}", BULLET))

story.append(Paragraph("<b>Secondary Objectives:</b>", BODY))
for item in [
    "Reduce false positives in churn detection",
    "Improve interpretability of ML models for regulatory compliance",
    "Enable scenario-based what-if churn risk analysis",
]:
    story.append(Paragraph(f"• {item}", BULLET))

# ══ 2. DATASET ════════════════════════════════════════════════
story.append(Paragraph("2. Dataset Description", H1))
story.append(Paragraph(
    "The dataset contains records of 10,000 European bank customers from France, Germany, "
    "and Spain, sourced from the European Central Bank. The target variable is 'Exited' — "
    "1 indicates the customer churned, 0 indicates retention.", BODY))

ds_data = [
    ['Column', 'Description', 'Type'],
    ['CustomerId', 'Unique customer identifier', 'Drop'],
    ['Surname', 'Customer surname', 'Drop'],
    ['CreditScore', 'Customer creditworthiness (300-900)', 'Numeric'],
    ['Geography', 'Country: France/Spain/Germany', 'Categorical'],
    ['Gender', 'Male / Female', 'Categorical'],
    ['Age', 'Customer age in years', 'Numeric'],
    ['Tenure', 'Years with the bank (0-10)', 'Numeric'],
    ['Balance', 'Account balance in Euros', 'Numeric'],
    ['NumOfProducts', 'Number of bank products (1-4)', 'Numeric'],
    ['HasCrCard', 'Credit card ownership (0/1)', 'Binary'],
    ['IsActiveMember', 'Active member flag (0/1)', 'Binary'],
    ['EstimatedSalary', 'Estimated annual salary (€)', 'Numeric'],
    ['Exited', '1=Churned, 0=Retained (TARGET)', 'Target'],
]
t = Table(ds_data, colWidths=[4*cm, 8.5*cm, 3*cm])
t.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1a237e')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS', (0,1), (-1,-2), [colors.white, colors.HexColor('#f5f5f5')]),
    ('BACKGROUND', (0,13), (-1,13), colors.HexColor('#fff9c4')),
    ('FONTNAME', (0,13), (-1,13), 'Helvetica-Bold'),
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('ALIGN', (0,0), (-1,-1), 'LEFT'),
    ('PADDING', (0,0), (-1,-1), 5),
]))
story.append(t)
story.append(Spacer(1, 0.5*cm))

story.append(Paragraph("2.1 Class Distribution", H2))
story.append(Paragraph(
    "The dataset is imbalanced: 79.6% customers were retained (7,963) and 20.4% churned (2,037). "
    "This imbalance was addressed using class_weight='balanced' for tree-based models and "
    "scale_pos_weight parameter for XGBoost.", BODY))
story.append(plot("01_churn_distribution.png", width=14*cm))
story.append(Paragraph("Figure 1: Churn Distribution — 20.4% customers churned", CAPTION))

# ══ 3. EDA ════════════════════════════════════════════════════
story.append(Paragraph("3. Exploratory Data Analysis (EDA)", H1))

story.append(Paragraph("3.1 Churn by Geography and Gender", H2))
story.append(plot("02_churn_geo_gender.png", width=14*cm))
story.append(Paragraph("Figure 2: Churn rate by country and gender", CAPTION))
story.append(Paragraph(
    "Germany shows the highest churn rate (~32%), significantly above France and Spain (~16%). "
    "Female customers churn at a higher rate (~25%) compared to male customers (~16%). "
    "These geographic and demographic patterns suggest targeted regional retention strategies.", BODY))

story.append(Paragraph("3.2 Age and Balance Distribution", H2))
story.append(plot("03_age_balance_dist.png", width=14*cm))
story.append(Paragraph("Figure 3: Distribution of Age and Balance for churned vs retained customers", CAPTION))
story.append(Paragraph(
    "Churned customers tend to be older (peak around 40-50 years) compared to retained customers "
    "(peak around 30-35 years). Balance distribution shows that customers with both very low "
    "and moderate-to-high balances exhibit different churn patterns.", BODY))

story.append(Paragraph("3.3 Correlation Analysis", H2))
story.append(plot("04_correlation_heatmap.png", width=13*cm))
story.append(Paragraph("Figure 4: Feature correlation heatmap", CAPTION))
story.append(Paragraph(
    "Age shows the strongest positive correlation with churn (0.29). "
    "IsActiveMember has a negative correlation (-0.16), indicating active members are less likely to churn. "
    "NumOfProducts shows a slight positive correlation, particularly driven by customers with 3-4 products.", BODY))

story.append(Paragraph("3.4 Products and Activity Analysis", H2))
story.append(plot("05_products_activity.png", width=14*cm))
story.append(Paragraph("Figure 5: Churn rate by number of products and activity status", CAPTION))
story.append(Paragraph(
    "Customers with 3-4 products have extremely high churn rates (>80%), suggesting over-selling. "
    "Inactive members churn at nearly 2x the rate of active members (27% vs 14%).", BODY))

# ══ 4. METHODOLOGY ════════════════════════════════════════════
story.append(PageBreak())
story.append(Paragraph("4. Analytical Methodology", H1))

story.append(Paragraph("4.1 Data Preprocessing", H2))
for step in [
    "Removed non-informative columns: CustomerId, Surname, Year",
    "Applied one-hot encoding for Geography (France/Germany/Spain) and Gender",
    "No missing values found in the dataset",
    "Applied StandardScaler for distance-based models (Logistic Regression)",
]:
    story.append(Paragraph(f"• {step}", BULLET))

story.append(Paragraph("4.2 Feature Engineering", H2))
story.append(Paragraph("Four derived features were created to capture behavioral patterns:", BODY))
fe_data = [
    ['Feature', 'Formula', 'Rationale'],
    ['Balance_Salary_Ratio', 'Balance / (Salary + 1)', 'Financial health indicator'],
    ['Age_Tenure_Interaction', 'Age × Tenure', 'Long-term loyalty signal'],
    ['Product_Density', 'NumProducts / (Tenure + 1)', 'Product acquisition rate'],
    ['CreditScore_Age_Ratio', 'CreditScore / Age', 'Credit development rate'],
]
ft = Table(fe_data, colWidths=[5*cm, 5*cm, 5.5*cm])
ft.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#283593')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#e8eaf6')]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('PADDING', (0,0), (-1,-1), 5),
]))
story.append(ft)
story.append(Spacer(1, 0.4*cm))

story.append(Paragraph("4.3 Train-Test Strategy", H2))
for item in [
    "80-20 stratified train-test split (preserving churn class ratio)",
    "Random state = 42 for reproducibility",
    "Final dataset: 17 features, 8,000 training samples, 2,000 test samples",
]:
    story.append(Paragraph(f"• {item}", BULLET))

story.append(Paragraph("4.4 Models Implemented", H2))
models_data = [
    ['Model', 'Key Parameters', 'Purpose'],
    ['Logistic Regression', 'max_iter=1000, class_weight=balanced', 'Interpretability baseline'],
    ['Decision Tree', 'class_weight=balanced', 'Rule-based baseline'],
    ['Random Forest', 'n_estimators=100, class_weight=balanced', 'Ensemble — low variance'],
    ['Gradient Boosting', 'n_estimators=100', 'Sequential boosting'],
    ['XGBoost', 'n_estimators=100, scale_pos_weight=4', 'Advanced boosting'],
]
mt = Table(models_data, colWidths=[4.5*cm, 6.5*cm, 4.5*cm])
mt.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#4a148c')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f3e5f5')]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('PADDING', (0,0), (-1,-1), 5),
]))
story.append(mt)
story.append(Spacer(1, 0.4*cm))

# ══ 5. RESULTS ════════════════════════════════════════════════
story.append(Paragraph("5. Results and Model Evaluation", H1))

story.append(Paragraph("5.1 Model Performance Comparison", H2))
story.append(plot("06_model_comparison.png", width=15*cm))
story.append(Paragraph("Figure 6: Model performance comparison across all metrics", CAPTION))

with open("models/results.json") as f:
    res = json.load(f)

results_table = [['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']]
for model_name, metrics in res.items():
    results_table.append([
        model_name,
        f"{metrics['accuracy']}%",
        f"{metrics['precision']}%",
        f"{metrics['recall']}%",
        f"{metrics['f1']}%",
        f"{metrics['roc_auc']}%",
    ])

rt = Table(results_table, colWidths=[4*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm])
rt.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1a237e')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f5f5f5')]),
    # Highlight best rows
    ('BACKGROUND', (0,3), (-1,3), colors.HexColor('#c8e6c9')),  # Random Forest
    ('BACKGROUND', (0,4), (-1,4), colors.HexColor('#a5d6a7')),  # Gradient Boosting
    ('FONTNAME', (0,4), (-1,4), 'Helvetica-Bold'),
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (1,0), (-1,-1), 'CENTER'),
    ('PADDING', (0,0), (-1,-1), 5),
]))
story.append(rt)
story.append(Paragraph("Table 2: Model performance metrics (highlighted = best performing)", CAPTION))

story.append(Paragraph("5.2 ROC Curves", H2))
story.append(plot("07_roc_curves.png", width=12*cm))
story.append(Paragraph("Figure 7: ROC curves for all models", CAPTION))
story.append(Paragraph(
    "Gradient Boosting achieves the highest AUC of 86.9%, followed by Random Forest at 85.3%. "
    "Both significantly outperform the random classifier baseline (AUC=50%).", BODY))

story.append(Paragraph("5.3 Confusion Matrix (XGBoost)", H2))
story.append(plot("08_confusion_matrix.png", width=9*cm))
story.append(Paragraph("Figure 8: XGBoost confusion matrix on test set (2,000 samples)", CAPTION))

story.append(Paragraph("5.4 Feature Importance", H2))
story.append(plot("09_feature_importance.png", width=13*cm))
story.append(Paragraph("Figure 9: XGBoost feature importance ranking", CAPTION))

story.append(Paragraph("5.5 SHAP Analysis", H2))
story.append(plot("11_shap_summary.png", width=13*cm))
story.append(Paragraph("Figure 10: SHAP summary plot — feature impact on churn prediction", CAPTION))
story.append(Paragraph(
    "SHAP analysis confirms Age as the dominant churn driver — higher age strongly increases churn probability. "
    "NumOfProducts shows a non-linear effect: 1-2 products reduce churn, while 3-4 products dramatically "
    "increase churn risk. IsActiveMember consistently reduces churn probability.", BODY))

# ══ 6. KEY FINDINGS ═══════════════════════════════════════════
story.append(Paragraph("6. Key Findings and Business Insights", H1))

findings = [
    ("Age is the Top Churn Predictor",
     "Customers aged 40-60 have significantly higher churn rates. Banks should design "
     "specific retention programs for middle-aged and senior customers."),
    ("Germany Needs Special Attention",
     "German customers churn at ~32% vs ~16% for France and Spain. "
     "Region-specific retention strategies and product customization are recommended."),
    ("Inactive Members are High Risk",
     "Inactive members churn at nearly 2x the rate. Engagement campaigns, "
     "mobile app usage incentives, and regular check-ins can reduce this."),
    ("Product Over-selling Backfires",
     "Customers with 3-4 products have >80% churn rate. Banks should "
     "focus on product quality and fit rather than volume."),
    ("Gender Disparity Exists",
     "Female customers churn ~9% more than males. Gender-targeted "
     "communication and product offers may help bridge this gap."),
    ("Zero Balance is a Warning Sign",
     "Customers maintaining zero balance are at higher churn risk. "
     "Proactive outreach for dormant accounts is recommended."),
]

for title, desc in findings:
    story.append(Paragraph(f"<b>{title}</b>", H2))
    story.append(Paragraph(desc, BODY))

# ══ 7. RECOMMENDATIONS ════════════════════════════════════════
story.append(Paragraph("7. Business Recommendations", H1))

recs = [
    ["Priority", "Action", "Target Segment"],
    ["🔴 High", "Launch personalized retention campaigns", "Age 40-60, Germany"],
    ["🔴 High", "Re-engagement program for inactive members", "IsActiveMember = 0"],
    ["🟡 Medium", "Review product bundling strategy", "NumOfProducts = 3 or 4"],
    ["🟡 Medium", "Gender-specific loyalty programs", "Female customers"],
    ["🟢 Low", "Dormant account activation drives", "Balance = 0 customers"],
    ["🟢 Low", "Regular satisfaction surveys", "Tenure < 2 years"],
]
rec_t = Table(recs, colWidths=[2.5*cm, 8.5*cm, 4.5*cm])
rec_t.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1b5e20')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#e8f5e9')]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('PADDING', (0,0), (-1,-1), 6),
]))
story.append(rec_t)
story.append(Spacer(1, 0.5*cm))

# ══ 8. DELIVERABLES ═══════════════════════════════════════════
story.append(Paragraph("8. Project Deliverables", H1))
for item in [
    "ML Pipeline Script (ml_pipeline.py) — Complete preprocessing, training, and evaluation",
    "Streamlit Web Application (app.py) — Interactive churn risk calculator",
    "Trained Models — XGBoost + Gradient Boosting saved as .pkl files",
    "11 Visualization Plots — EDA, model comparison, SHAP analysis",
    "Research Paper (this document) — Full analysis and findings",
]:
    story.append(Paragraph(f"✅ {item}", BULLET))

# ══ 9. CONCLUSION ═════════════════════════════════════════════
story.append(Paragraph("9. Conclusion", H1))
story.append(Paragraph(
    "This project successfully developed a comprehensive bank customer churn prediction system "
    "using machine learning. Gradient Boosting emerged as the best model with 87.1% accuracy "
    "and 86.9% ROC-AUC, providing reliable churn probability scores.", BODY))
story.append(Paragraph(
    "The project reframes customer churn from a behavioral and relationship-strength perspective. "
    "By focusing on engagement metrics and product utilization rather than demographics alone, "
    "it provides actionable insights for retention strategy design, product optimization, and "
    "customer loyalty enhancement.", BODY))
story.append(Paragraph(
    "The Streamlit web application enables bank staff to input customer details and immediately "
    "receive churn risk scores, making the ML model accessible for real-world business use. "
    "SHAP explainability ensures regulatory compliance and builds business trust in the model.", BODY))

story.append(Spacer(1, 0.5*cm))
story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
story.append(Spacer(1, 0.2*cm))
story.append(Paragraph(
    "Project by: Unified Mentor Internship | Dataset: European Central Bank | Models: Scikit-learn, XGBoost | Explainability: SHAP",
    sty('FT', fontSize=8, textColor=colors.grey, alignment=1)))

doc.build(story)
print("Research paper PDF created!")
