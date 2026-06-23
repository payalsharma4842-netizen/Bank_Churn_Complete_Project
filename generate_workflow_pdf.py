from reportlab.lib.pagesizes import A4
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable, PageBreak)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm

# Define PDF Page Settings
W, H = A4
doc = SimpleDocTemplate(
    "Project_Workflow_Details.pdf",
    pagesize=A4,
    rightMargin=2.0*cm, leftMargin=2.0*cm,
    topMargin=2.0*cm, bottomMargin=2.0*cm
)

styles = getSampleStyleSheet()

# Custom Styles
def sty(name, **kw):
    return ParagraphStyle(name, parent=styles['Normal'], **kw)

TITLE = sty('T', fontSize=20, textColor=colors.HexColor('#1a237e'),
            fontName='Helvetica-Bold', spaceAfter=8, alignment=1)
SUBTITLE = sty('ST', fontSize=12, textColor=colors.HexColor('#455a64'),
               fontName='Helvetica-Oblique', spaceAfter=12, alignment=1)
H1 = sty('H1', fontSize=13, textColor=colors.white,
          fontName='Helvetica-Bold', spaceAfter=6, spaceBefore=14,
          backColor=colors.HexColor('#0d1b6e'), leftIndent=-5,
          borderPad=6, alignment=0) # Left-aligned clean headers
H2 = sty('H2', fontSize=10.5, textColor=colors.HexColor('#1565c0'),
          fontName='Helvetica-Bold', spaceAfter=4, spaceBefore=10)
BODY = sty('B', fontSize=9.5, spaceAfter=5, leading=14, textColor=colors.HexColor('#212121'))
BULLET = sty('BL', fontSize=9.5, leftIndent=15, spaceAfter=3, leading=13, textColor=colors.HexColor('#212121'))
CODE = sty('C', fontSize=8, fontName='Courier', textColor=colors.HexColor('#c62828'), leading=11)
TABLE_HEADER = sty('TH', fontSize=9, fontName='Helvetica-Bold', textColor=colors.white, leading=12)
TABLE_BODY = sty('TB', fontSize=8.5, textColor=colors.HexColor('#212121'), leading=12)

story = []

# Title Section
story.append(Paragraph("BANK CUSTOMER CHURN PREDICTION", TITLE))
story.append(Paragraph("Project ko chalane aur iske workflow ko samajhne ki poori Hinglish guide", SUBTITLE))
story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#1a237e'), spaceAfter=15))

# Introduction
story.append(Paragraph("<b>Overview:</b> Is document me Bank Customer Churn Prediction System ke step-by-step technical workflow aur system architecture ke baare me bataya gaya hai. Is system me data load karne se lekar, models ko train karna, SHAP explainability use karna aur interactive Streamlit app par real-time predictions dikhana shamil hai.", BODY))
story.append(Spacer(1, 0.3*cm))

# Phase 1: Data Ingestion & EDA
story.append(Paragraph("Phase 1: Data Load aur EDA (Exploratory Data Analysis)", H1))
story.append(Paragraph("<b>1. Data Loading:</b> Sabse pehle raw customer records ko <code>data/European_Bank.csv</code> se read kiya jata hai jisme 10,000 customers ka data hai. Churn predictions me jo columns help nahi karte, jaise <code>CustomerId</code>, <code>Surname</code>, aur <code>Year</code>, unhe data leakage se bachne ke liye drop kar diya jata hai.", BODY))
story.append(Paragraph("<b>2. Key EDA Findings (Main Results):</b>", H2))
story.append(Paragraph("• <b>Class Imbalance:</b> Dataset me 20.4% customers churned hain ('Exited' = 1) aur 79.6% retained (active) hain ('Exited' = 0). Is imbalance ko training ke dauran solve kiya gaya hai.", BULLET))
story.append(Paragraph("• <b>Geographic Risk:</b> Germany ke customers ka churn rate sabse zyada (~32%) hai, jo ki France aur Spain (~16%) ke mukabale double hai.", BULLET))
story.append(Paragraph("• <b>Age Factor:</b> Age sabse bada churn predictor hai. 40 se 60 saal ke age group wale customers sabse zyada bank chhodte hain.", BULLET))
story.append(Paragraph("• <b>Over-selling:</b> Jo customers 3 ya 4 bank products use karte hain, unka churn hone ka chance sabse high (>80%) ho jata hai.", BULLET))
story.append(Paragraph("• <b>Activity Status:</b> Inactive members ka churn rate (27%) active members (14%) ke mukabale double hai.", BULLET))
story.append(Spacer(1, 0.2*cm))

# Phase 2: Feature Engineering & Preprocessing
story.append(Paragraph("Phase 2: Preprocessing aur Feature Engineering", H1))
story.append(Paragraph("Data ke complex patterns ko capture karne ke liye 4 naye high-impact features banaye gaye hain:", BODY))

fe_data = [
    [Paragraph('<b>Feature Name</b>', TABLE_HEADER), Paragraph('<b>Formula / logic</b>', TABLE_HEADER), Paragraph('<b>Business Reason (Kyun banaya)</b>', TABLE_HEADER)],
    [Paragraph('Balance_Salary_Ratio', TABLE_BODY), Paragraph('Balance / (Salary + 1)', TABLE_BODY), Paragraph('Customer ki overall financial dependency aur health ko check karne ke liye.', TABLE_BODY)],
    [Paragraph('Age_Tenure_Interaction', TABLE_BODY), Paragraph('Age * Tenure', TABLE_BODY), Paragraph('Age ke sath-sath bank loyalty ke connection ko measure karne ke liye.', TABLE_BODY)],
    [Paragraph('Product_Density', TABLE_BODY), Paragraph('Products / (Tenure + 1)', TABLE_BODY), Paragraph('Tenure ke hisab se products khareedne ki speed check karne ke liye.', TABLE_BODY)],
    [Paragraph('CreditScore_Age_Ratio', TABLE_BODY), Paragraph('CreditScore / Age', TABLE_BODY), Paragraph('Customer ke life lifespan ke hisab se credit history normalize karne ke liye.', TABLE_BODY)]
]
t_fe = Table(fe_data, colWidths=[4.5*cm, 4.5*cm, 8*cm])
t_fe.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0d1b6e')),
    ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f5f5f5')]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('PADDING', (0,0), (-1,-1), 6),
]))
story.append(t_fe)
story.append(Spacer(1, 0.2*cm))
story.append(Paragraph("<b>Preprocessing Pipeline:</b> Categorical variables (Geography, Gender) ko dummy variables me convert kiya jata hai (one-hot encoding). Phir pure data ko 80% training aur 20% testing split me divide karte hain. Numeric values ko normalize karne ke liye <code>StandardScaler</code> use kiya jata hai.", BODY))

# Phase 3: Model Training
story.append(PageBreak())
story.append(Paragraph("Phase 3: Model Training aur Performance Metrics", H1))
story.append(Paragraph("System me parallel me 5 alag-alag machine learning models ko train kiya jata hai:", BODY))

models_data = [
    [Paragraph('<b>Algorithm</b>', TABLE_HEADER), Paragraph('<b>Accuracy</b>', TABLE_HEADER), Paragraph('<b>Precision</b>', TABLE_HEADER), Paragraph('<b>Recall</b>', TABLE_HEADER), Paragraph('<b>F1-Score</b>', TABLE_HEADER), Paragraph('<b>ROC-AUC</b>', TABLE_HEADER)],
    [Paragraph('Logistic Regression', TABLE_BODY), Paragraph('70.85%', TABLE_BODY), Paragraph('38.63%', TABLE_BODY), Paragraph('73.46%', TABLE_BODY), Paragraph('50.64%', TABLE_BODY), Paragraph('77.91%', TABLE_BODY)],
    [Paragraph('Decision Tree', TABLE_BODY), Paragraph('78.40%', TABLE_BODY), Paragraph('46.82%', TABLE_BODY), Paragraph('45.21%', TABLE_BODY), Paragraph('46.00%', TABLE_BODY), Paragraph('66.04%', TABLE_BODY)],
    [Paragraph('Random Forest', TABLE_BODY), Paragraph('86.05%', TABLE_BODY), Paragraph('77.83%', TABLE_BODY), Paragraph('43.98%', TABLE_BODY), Paragraph('56.20%', TABLE_BODY), Paragraph('85.34%', TABLE_BODY)],
    [Paragraph('Gradient Boosting', TABLE_BODY), Paragraph('87.15%', TABLE_BODY), Paragraph('79.76%', TABLE_BODY), Paragraph('49.39%', TABLE_BODY), Paragraph('61.00%', TABLE_BODY), Paragraph('86.90%', TABLE_BODY)],
    [Paragraph('XGBoost', TABLE_BODY), Paragraph('82.25%', TABLE_BODY), Paragraph('55.73%', TABLE_BODY), Paragraph('62.16%', TABLE_BODY), Paragraph('58.77%', TABLE_BODY), Paragraph('82.63%', TABLE_BODY)]
]
t_mod = Table(models_data, colWidths=[4.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 2.5*cm])
t_mod.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0d1b6e')),
    ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ('BACKGROUND', (0,4), (-1,4), colors.HexColor('#e8f5e9')), # Best model ko highlight kiya
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('PADDING', (0,0), (-1,-1), 6),
]))
story.append(t_mod)
story.append(Spacer(1, 0.2*cm))
story.append(Paragraph("<b>Class Imbalance Handling:</b> Churn data imbalance hone ke kaaran Random Forest me <code>class_weight='balanced'</code> aur XGBoost me <code>scale_pos_weight=4</code> ka use kiya gaya hai taaki models churned customers ko accurely identify kar sakein.", BODY))

# Phase 4: Model Explainability & Serialization
story.append(Paragraph("Phase 4: Explainability (SHAP) aur Files Saving", H1))
story.append(Paragraph("<b>1. SHAP Interpretability (Explainable AI):</b> Machine learning models aamtaur par black-box hote hain. Isliye is workflow me SHAP values integrate ki gayi hain, jo real-time me ye show karti hain ki customer ka kaunsa feature churn prediction ko kitna badha raha hai ya ghata raha hai.", BODY))
story.append(Paragraph("<b>2. Model Export:</b> Train hone ke baad models aur scalers ko downstream applications ke liye <code>models/</code> folder me save kar diya jata hai:", BODY))
story.append(Paragraph("• <code>xgboost_model.pkl</code>: Final trained machine learning model file.", BULLET))
story.append(Paragraph("• <code>scaler.pkl</code>: Normalization ke liye use hone wali standard scaler configuration file.", BULLET))
story.append(Paragraph("• <code>feature_names.pkl</code>: Model input ke columns ka exact sequence.", BULLET))

# Phase 5: Streamlit Web Dashboard
story.append(Paragraph("Phase 5: Interactive Web Dashboard (Streamlit App)", H1))
story.append(Paragraph("Business users aur non-technical logo ke liye dashboard (<code>app.py</code>) banaya gaya hai jisse prediction karna aasan ho sake:", BODY))
story.append(Paragraph("• <b>User Sidebar:</b> Yahan user customer ki general information (Age, Country, Gender), financial factors (Balance, Credit Score, Salary), aur banking activity values ko drop-down aur sliders se badal sakta hai.", BULLET))
story.append(Paragraph("• <b>Real-time Risk Scoring:</b> System probability calculation ke basis par directly risk classes evaluate karta hai:", BULLET))

risk_data = [
    [Paragraph('<b>Risk Level</b>', TABLE_HEADER), Paragraph('<b>Probability Threshold</b>', TABLE_HEADER), Paragraph('<b>Actionable Recommendation (Kya karna chahiye)</b>', TABLE_HEADER)],
    [Paragraph('🔴 HIGH RISK', TABLE_BODY), Paragraph('>= 70%', TABLE_BODY), Paragraph('Immediate outreach karein, special rewards/offers de kar retention call karein.', TABLE_BODY)],
    [Paragraph('🟡 MEDIUM RISK', TABLE_BODY), Paragraph('40% - 69%', TABLE_BODY), Paragraph('Closely monitor karein, customized feedback emails aur features push karein.', TABLE_BODY)],
    [Paragraph('🟢 LOW RISK', TABLE_BODY), Paragraph('< 40%', TABLE_BODY), Paragraph('Standard relationship maintain rakhein aur satisfaction surveys send karein.', TABLE_BODY)]
]
t_risk = Table(risk_data, colWidths=[3.5*cm, 4.5*cm, 9*cm])
t_risk.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0d1b6e')),
    ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('PADDING', (0,0), (-1,-1), 6),
]))
story.append(t_risk)
story.append(Spacer(1, 0.4*cm))

# Phase 6: Beginner's Step-by-Step Execution Guide
story.append(PageBreak())
story.append(Paragraph("Phase 6: Beginner's Step-by-Step Execution Guide", H1))
story.append(Paragraph("Agar koi naya user is project ko first time use kar raha hai, toh Windows par ise chalane ka step-by-step tareeqa niche diya gaya hai. Apne computer me <b>Command Prompt (CMD)</b> ya <b>PowerShell</b> open karein, project folder ke andar jayein, aur in commands ko ek ke baad ek run karein:", BODY))
story.append(Spacer(1, 0.2*cm))

cmd_data = [
    [Paragraph('<b>Step Number & Name</b>', TABLE_HEADER), Paragraph('<b>Command Line (Run in CMD/PowerShell)</b>', TABLE_HEADER), Paragraph('<b>Kya Hoga (Expected Outcome)</b>', TABLE_HEADER)],
    
    [Paragraph('<b>Step 1: Install Dependencies</b>', TABLE_BODY), 
     Paragraph('<code>pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap streamlit reportlab</code>', CODE), 
     Paragraph('Project ke liye zaroori saari Python external libraries install ho jayengi. Ise sirf ek baar hi chalana padta hai.', TABLE_BODY)],
     
    [Paragraph('<b>Step 2: Train Models</b>', TABLE_BODY), 
     Paragraph('<code>python ml_pipeline.py</code>', CODE), 
     Paragraph('Data load hoga, saare models train honge aur evaluations ke 11 visualization plots auto-generate hokar <code>plots/</code> folder me save ho jayenge.', TABLE_BODY)],
     
    [Paragraph('<b>Step 3: Launch Web App</b>', TABLE_BODY), 
     Paragraph('<code>python -m streamlit run app.py</code>', CODE), 
     Paragraph('Ek local web server chalu hoga. Prompt aane par email khali chhod kar <b>Enter</b> daba dein. Browser me predictions dashboard auto-open ho jayega.', TABLE_BODY)],
     
    [Paragraph('<b>Step 4: Generate Reports</b>', TABLE_BODY), 
     Paragraph('<code>python create_report.py</code>', CODE), 
     Paragraph('Pure project data aur results ko analysis karke ek professional Research Paper PDF (<code>Churn_Research_Paper.pdf</code>) generate ho jayegi.', TABLE_BODY)]
]

t_cmd = Table(cmd_data, colWidths=[3.5*cm, 7.2*cm, 6.3*cm])
t_cmd.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0d1b6e')),
    ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f9f9f9')]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
    ('PADDING', (0,0), (-1,-1), 6),
]))
story.append(t_cmd)
story.append(Spacer(1, 0.4*cm))

# Footer
story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
story.append(Paragraph("End of Document | Bank Customer Churn Prediction System", sty('FT', fontSize=8, textColor=colors.grey, alignment=1)))

# Build PDF
doc.build(story)
print("Workflow PDF generated successfully!")
