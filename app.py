import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a237e, #283593);
        padding: 20px; border-radius: 12px;
        color: white; text-align: center; margin-bottom: 20px;
    }
    .metric-card {
        background: #f8f9fa; border-radius: 10px;
        padding: 15px; border-left: 5px solid #1a237e;
        margin: 5px 0;
    }
    .risk-high {
        background: #ffebee; border-left: 5px solid #f44336;
        padding: 15px; border-radius: 8px;
    }
    .risk-medium {
        background: #fff8e1; border-left: 5px solid #ff9800;
        padding: 15px; border-radius: 8px;
    }
    .risk-low {
        background: #e8f5e9; border-left: 5px solid #4caf50;
        padding: 15px; border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD MODEL ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("models/xgboost_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    return model, scaler, feature_names

model, scaler, feature_names = load_model()

# ── HEADER ───────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏦 Bank Customer Churn Predictor</h1>
    <p>Predictive Modeling & Risk Scoring for Bank Customer Churn</p>
    <p style="font-size:13px; opacity:0.8;">Powered by XGBoost + SHAP | European Central Bank Dataset</p>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ──────────────────────────────────────────────────
st.sidebar.markdown("## 📋 Customer Information")
st.sidebar.markdown("Fill in customer details below:")

with st.sidebar:
    st.markdown("### 👤 Personal Info")
    age = st.slider("Age", 18, 80, 35)
    gender = st.selectbox("Gender", ["Female", "Male"])
    geography = st.selectbox("Country", ["France", "Germany", "Spain"])

    st.markdown("### 💰 Financial Info")
    credit_score = st.slider("Credit Score", 300, 900, 650)
    balance = st.number_input("Account Balance (€)", 0.0, 300000.0, 50000.0, step=1000.0)
    estimated_salary = st.number_input("Estimated Annual Salary (€)", 0.0, 200000.0, 80000.0, step=1000.0)

    st.markdown("### 🏦 Banking Info")
    tenure = st.slider("Years with Bank", 0, 10, 3)
    num_products = st.selectbox("Number of Bank Products", [1, 2, 3, 4])
    has_cr_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
    is_active = st.selectbox("Active Member?", ["Yes", "No"])

    predict_btn = st.button("🔮 Predict Churn Risk", use_container_width=True)

# ── NAVIGATION TABS ──────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯 Churn Prediction", "📊 Data Insights", "📈 Model Performance"])

# ── TAB 1: PREDICTION ────────────────────────────────────────
with tab1:
    if predict_btn:
        # Prepare input
        input_dict = {
            'CreditScore': credit_score,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_products,
            'HasCrCard': 1 if has_cr_card == "Yes" else 0,
            'IsActiveMember': 1 if is_active == "Yes" else 0,
            'EstimatedSalary': estimated_salary,
            'Geography_France': 1 if geography == "France" else 0,
            'Geography_Germany': 1 if geography == "Germany" else 0,
            'Geography_Spain': 1 if geography == "Spain" else 0,
            'Gender_Female': 1 if gender == "Female" else 0,
            'Gender_Male': 1 if gender == "Male" else 0,
            'Balance_Salary_Ratio': balance / (estimated_salary + 1),
            'Age_Tenure_Interaction': age * tenure,
            'Product_Density': num_products / (tenure + 1),
            'CreditScore_Age_Ratio': credit_score / age,
        }

        input_df = pd.DataFrame([input_dict])[feature_names]
        prob = model.predict_proba(input_df)[0][1]
        prediction = 1 if prob >= 0.5 else 0

        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("### 🎯 Prediction Result")

            if prob >= 0.70:
                risk_level = "HIGH RISK"
                risk_color = "#f44336"
                risk_emoji = "🔴"
                risk_class = "risk-high"
                advice = "Immediate retention action needed! Offer special benefits, call the customer."
            elif prob >= 0.40:
                risk_level = "MEDIUM RISK"
                risk_color = "#ff9800"
                risk_emoji = "🟡"
                risk_class = "risk-medium"
                advice = "Monitor closely. Consider sending personalized offers or engagement campaigns."
            else:
                risk_level = "LOW RISK"
                risk_color = "#4caf50"
                risk_emoji = "🟢"
                risk_class = "risk-low"
                advice = "Customer is stable. Continue regular engagement."

            st.markdown(f"""
            <div class="{risk_class}">
                <h2 style="color:{risk_color}; margin:0">{risk_emoji} {risk_level}</h2>
                <h1 style="margin:5px 0; font-size:48px; color:{risk_color}">
                    {prob*100:.1f}%
                </h1>
                <p style="font-size:16px; margin:0">Probability of Churning</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"**💡 Recommendation:** {advice}")

            # Gauge chart
            fig, ax = plt.subplots(figsize=(6, 3), subplot_kw=dict(polar=False))
            ax.barh(0, prob, color=risk_color, height=0.4, alpha=0.85)
            ax.barh(0, 1 - prob, left=prob, color="#e0e0e0", height=0.4)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
            ax.set_yticks([])
            ax.axvline(x=0.5, color='orange', linestyle='--', linewidth=1.5, label='Threshold (50%)')
            ax.set_title(f"Churn Probability: {prob*100:.1f}%", fontweight='bold')
            ax.legend(loc='upper right', fontsize=9)
            st.pyplot(fig)
            plt.close()

        # Customer summary
        st.markdown("---")
        st.markdown("### 📋 Customer Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Age", f"{age} yrs")
        c2.metric("Balance", f"€{balance:,.0f}")
        c3.metric("Credit Score", credit_score)
        c4.metric("Products", num_products)

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Tenure", f"{tenure} yrs")
        c6.metric("Country", geography)
        c7.metric("Active Member", is_active)
        c8.metric("Has Credit Card", has_cr_card)

    else:
        st.info("👈 Fill in customer details in the sidebar and click **Predict Churn Risk**")

        # What-if scenario
        st.markdown("### 🔄 What-If Scenario Simulator")
        st.markdown("See how changing factors affects churn risk:")

        col1, col2 = st.columns(2)
        with col1:
            wi_age = st.slider("Age (What-If)", 18, 80, 45, key="wi_age")
            wi_balance = st.slider("Balance €k (What-If)", 0, 300, 50, key="wi_bal")
        with col2:
            wi_products = st.selectbox("Products (What-If)", [1, 2, 3, 4], key="wi_prod")
            wi_active = st.selectbox("Active? (What-If)", ["Yes", "No"], key="wi_act")

        wi_input = {
            'CreditScore': 650, 'Age': wi_age, 'Tenure': 3,
            'Balance': wi_balance * 1000, 'NumOfProducts': wi_products,
            'HasCrCard': 1, 'IsActiveMember': 1 if wi_active == "Yes" else 0,
            'EstimatedSalary': 80000,
            'Geography_France': 1, 'Geography_Germany': 0, 'Geography_Spain': 0,
            'Gender_Female': 1, 'Gender_Male': 0,
            'Balance_Salary_Ratio': (wi_balance * 1000) / 80001,
            'Age_Tenure_Interaction': wi_age * 3,
            'Product_Density': wi_products / 4,
            'CreditScore_Age_Ratio': 650 / wi_age,
        }
        wi_df = pd.DataFrame([wi_input])[feature_names]
        wi_prob = model.predict_proba(wi_df)[0][1]
        st.metric("Estimated Churn Probability", f"{wi_prob*100:.1f}%",
                  delta=f"{'High' if wi_prob > 0.5 else 'Low'} Risk")

# ── TAB 2: DATA INSIGHTS ─────────────────────────────────────
with tab2:
    st.markdown("### 📊 Dataset Insights")
    df = pd.read_csv("data/European_Bank.csv")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric("Churned Customers", f"{df['Exited'].sum():,}")
    col3.metric("Churn Rate", f"{df['Exited'].mean()*100:.1f}%")
    col4.metric("Countries", df['Geography'].nunique())

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        geo = df.groupby('Geography')['Exited'].mean() * 100
        ax.bar(geo.index, geo.values, color=['#2196F3', '#FF9800', '#9C27B0'])
        ax.set_title("Churn Rate by Country", fontweight='bold')
        ax.set_ylabel("Churn Rate (%)")
        for i, v in enumerate(geo.values):
            ax.text(i, v + 0.3, f'{v:.1f}%', ha='center', fontweight='bold')
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        df.groupby('NumOfProducts')['Exited'].mean().mul(100).plot(
            kind='bar', color='#FF9800', ax=ax, edgecolor='white')
        ax.set_title("Churn Rate by Number of Products", fontweight='bold')
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        st.pyplot(fig)
        plt.close()

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(6, 4))
        for label, color, lbl in zip([0, 1], ['#4CAF50', '#F44336'], ['Retained', 'Churned']):
            df[df['Exited'] == label]['Age'].hist(
                bins=25, alpha=0.6, color=color, label=lbl, ax=ax)
        ax.set_title("Age Distribution by Churn", fontweight='bold')
        ax.legend()
        st.pyplot(fig)
        plt.close()

    with col4:
        fig, ax = plt.subplots(figsize=(6, 4))
        active = df.groupby('IsActiveMember')['Exited'].mean() * 100
        ax.bar(['Inactive', 'Active'], active.values, color=['#F44336', '#4CAF50'])
        ax.set_title("Churn Rate: Active vs Inactive", fontweight='bold')
        ax.set_ylabel("Churn Rate (%)")
        for i, v in enumerate(active.values):
            ax.text(i, v + 0.3, f'{v:.1f}%', ha='center', fontweight='bold')
        st.pyplot(fig)
        plt.close()

# ── TAB 3: MODEL PERFORMANCE ─────────────────────────────────
with tab3:
    st.markdown("### 📈 Model Performance Summary")

    import json
    with open("models/results.json") as f:
        results_data = json.load(f)

    perf_df = pd.DataFrame(results_data).T.reset_index()
    perf_df.columns = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    st.dataframe(perf_df.style.highlight_max(
        subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
        color='#c8e6c9'), use_container_width=True)

    st.markdown("### 🏆 Best Model: Gradient Boosting")
    st.success("Gradient Boosting achieved highest Accuracy (87.1%) and ROC-AUC (86.89%)")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", "87.1%")
    col2.metric("Precision", "79.7%")
    col3.metric("Recall", "49.1%")
    col4.metric("F1-Score", "60.8%")
    col5.metric("ROC-AUC", "86.9%")

    st.markdown("### 📌 Key Findings")
    findings = [
        "🔴 **Age** is the strongest churn predictor — older customers churn more",
        "🔴 **Germany** has highest churn rate (~32%) vs France & Spain (~16%)",
        "🔴 **Inactive members** are 2x more likely to churn",
        "🟡 **Customers with 3-4 products** have very high churn rate",
        "🟡 **Balance** matters — zero balance customers tend to churn",
        "🟢 **Tenure** has low correlation — long-term customers also churn",
    ]
    for f in findings:
        st.markdown(f)
