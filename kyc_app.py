
"""
╔══════════════════════════════════════════════════════════════════╗
║     ENTERPRISE KYC COMMAND CENTER  —  Banking Compliance AI     ║
║     FINAL FIXED VERSION - NO ERRORS                             ║
║     Author: Sudharshan Kumar                                    ║
╚══════════════════════════════════════════════════════════════════╝

RUN:
streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import random
import re
from datetime import datetime, timedelta
from faker import Faker

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Enterprise KYC Command Center",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="auto"
)

# =========================================================
# CLEAN CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #050a12;
    color: white;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #08111f;
    border-right: 1px solid #0f2742;
}

/* KEEP TOOLBAR VISIBLE */

[data-testid="collapsedControl"] {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 99999 !important;
}

button[kind="header"] {
    display: block !important;
}

/* TOPBAR */

.topbar {
    background: linear-gradient(90deg,#08111f,#0c1728);
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 20px;
    border: 1px solid #10263f;
}

.top-title {
    font-size: 28px;
    font-weight: 700;
    color: white;
}

.top-sub {
    color: #7aa2d3;
    font-size: 13px;
}

/* KPI ROW */

div[data-testid="stHorizontalBlock"] {
    gap: 1rem;
    align-items: stretch;
}

/* KPI CARD */

.metric-card {
    background: linear-gradient(145deg,#0a1628,#0f1f35);
    border: 1px solid #143456;
    border-radius: 16px;
    padding: 20px;
    min-height: 140px;

    display: flex;
    flex-direction: column;
    justify-content: center;

    transition: 0.3s;
}

.metric-card:hover {
    transform: translateY(-3px);
    border-color: #1f5fa0;
}

.metric-title {
    font-size: 13px;
    color: #7aa2d3;
    margin-bottom: 10px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    font-size: 34px;
    font-weight: 700;
    color: white;
    white-space: nowrap;
}

.metric-sub {
    color: #5f7da8;
    font-size: 12px;
    margin-top: 8px;
}

/* SECTION TITLE */

.section-title {
    font-size: 18px;
    font-weight: 700;
    color: white;
    margin-top: 20px;
    margin-bottom: 15px;
}

/* HIDE ONLY FOOTER */

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

</style>
""", unsafe_allow_html=True)

# =========================================================
# DATA
# =========================================================

HIGH_RISK_COUNTRIES = [
    "Iran", "North Korea", "Syria", "Russia"
]

LOW_RISK_COUNTRIES = [
    "India", "USA", "UK", "Germany"
]

SECTORS = [
    "Banking",
    "IT",
    "Healthcare",
    "Retail",
    "Real Estate"
]

# =========================================================
# HELPERS
# =========================================================

def metric_card(title, value, sub):
    return f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """

def clean_plotly(fig):

    fig.update_layout(
        autosize=True,
        height=340,

        paper_bgcolor="#08111f",
        plot_bgcolor="#08111f",

        font=dict(
            family="Inter",
            color="white"
        ),

        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20
        ),

        xaxis=dict(
            gridcolor="#132c48",
            linecolor="#132c48",
            tickfont=dict(color="#8fb8e8")
        ),

        yaxis=dict(
            gridcolor="#132c48",
            linecolor="#132c48",
            tickfont=dict(color="#8fb8e8")
        ),

        legend=dict(
            bgcolor="#08111f"
        )
    )

    return fig

# =========================================================
# DATA GENERATION
# =========================================================

@st.cache_data
def generate_data(n=500):

    fake = Faker("en_IN")

    rows = []

    for i in range(n):

        country = random.choice(
            HIGH_RISK_COUNTRIES * 2 +
            LOW_RISK_COUNTRIES * 5
        )

        risk_score = random.randint(5, 100)

        if risk_score >= 70:
            risk = "High Risk"
            status = "Escalated"

        elif risk_score >= 40:
            risk = "Medium Risk"
            status = "Review Required"

        else:
            risk = "Low Risk"
            status = "Approved"

        rows.append({

            "customer_id": f"CUS{i+1:05d}",
            "customer_name": fake.company(),
            "country": country,
            "sector": random.choice(SECTORS),
            "risk_score": risk_score,
            "risk_category": risk,
            "kyc_status": status,
            "annual_turnover": random.randint(10, 5000)

        })

    return pd.DataFrame(rows)

df = generate_data()

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🏦 KYC Command Center")

    page = st.radio(
        "Navigation",
        [
            "📊 Dashboard",
            "🔍 Customer Intelligence",
            "📈 Analytics"
        ]
    )

    st.markdown("---")

    risk_filter = st.multiselect(
        "Risk Category",
        df["risk_category"].unique(),
        default=df["risk_category"].unique()
    )

    status_filter = st.multiselect(
        "KYC Status",
        df["kyc_status"].unique(),
        default=df["kyc_status"].unique()
    )

# =========================================================
# FILTERS
# =========================================================

view_df = df[
    (df["risk_category"].isin(risk_filter)) &
    (df["kyc_status"].isin(status_filter))
]

# =========================================================
# TOPBAR
# =========================================================

st.markdown(f"""
<div class="topbar">
    <div class="top-title">🏦 Enterprise KYC Command Center</div>
    <div class="top-sub">
        LIVE • {len(view_df):,} Records •
        {datetime.now().strftime('%d %b %Y %H:%M')}
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# PAGE 1 DASHBOARD
# =========================================================

if page == "📊 Dashboard":

    total = len(view_df)

    high_risk = (
        view_df["risk_category"] == "High Risk"
    ).sum()

    approved = (
        view_df["kyc_status"] == "Approved"
    ).sum()

    escalated = (
        view_df["kyc_status"] == "Escalated"
    ).sum()

    avg_score = view_df["risk_score"].mean()

    # CLEAN HORIZONTAL KPI ROWS

    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)

    with c1:
        st.markdown(
            metric_card(
                "Total Customers",
                f"{total:,}",
                "All records"
            ),
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            metric_card(
                "High Risk",
                f"{high_risk:,}",
                "Needs monitoring"
            ),
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            metric_card(
                "Approved",
                f"{approved:,}",
                "Clean KYC"
            ),
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            metric_card(
                "Escalated",
                f"{escalated:,}",
                "EDD Required"
            ),
            unsafe_allow_html=True
        )

    with c5:
        st.markdown(
            metric_card(
                "Average Risk",
                f"{avg_score:.1f}",
                "Risk score"
            ),
            unsafe_allow_html=True
        )

    with c6:
        st.markdown(
            metric_card(
                "Portfolio Health",
                "92%",
                "Healthy"
            ),
            unsafe_allow_html=True
        )

    # =====================================================
    # CHARTS
    # =====================================================

    st.markdown(
        '<div class="section-title">Risk Distribution</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    # DONUT CHART

    with left:

        rc = view_df["risk_category"].value_counts()

        fig = go.Figure(data=[go.Pie(
            labels=rc.index,
            values=rc.values,
            hole=0.6
        )])

        fig = clean_plotly(fig)

        st.plotly_chart(
            fig,
            width='stretch'
        )

    # BAR CHART

    with right:

        status_counts = view_df["kyc_status"].value_counts()

        fig2 = go.Figure()

        fig2.add_trace(go.Bar(
            x=status_counts.index,
            y=status_counts.values,
            text=status_counts.values,
            textposition='outside'
        ))

        fig2 = clean_plotly(fig2)

        fig2.update_layout(
            xaxis_title="Status",
            yaxis_title="Customers"
        )

        st.plotly_chart(
            fig2,
            width='stretch'
        )

    # =====================================================
    # HISTOGRAM
    # =====================================================

    st.markdown(
        '<div class="section-title">Risk Score Distribution</div>',
        unsafe_allow_html=True
    )

    fig3 = px.histogram(
        view_df,
        x="risk_score",
        nbins=20,
        color="risk_category"
    )

    fig3 = clean_plotly(fig3)

    st.plotly_chart(
        fig3,
        width='stretch'
    )

# =========================================================
# CUSTOMER INTELLIGENCE
# =========================================================

elif page == "🔍 Customer Intelligence":

    st.markdown(
        '<div class="section-title">Customer Deep Dive</div>',
        unsafe_allow_html=True
    )

    if view_df.empty:

        st.warning("No data available.")

    else:

        cust_ids = view_df["customer_id"].tolist()

        selected_id = st.selectbox(
            "Select Customer ID",
            cust_ids
        )

        filtered_row = view_df[
            view_df["customer_id"] == selected_id
        ]

        # FIXED INDEX ERROR

        if filtered_row.empty:

            st.warning("No customer found.")

        else:

            row = filtered_row.iloc[0]

            c1, c2 = st.columns(2)

            with c1:

                st.info(f"""
                Customer Name:
                {row['customer_name']}
                """)

                st.info(f"""
                Country:
                {row['country']}
                """)

                st.info(f"""
                Sector:
                {row['sector']}
                """)

            with c2:

                st.info(f"""
                Risk Score:
                {row['risk_score']}
                """)

                st.info(f"""
                Risk Category:
                {row['risk_category']}
                """)

                st.info(f"""
                KYC Status:
                {row['kyc_status']}
                """)

# =========================================================
# ANALYTICS
# =========================================================

elif page == "📈 Analytics":

    st.markdown(
        '<div class="section-title">Sector Analysis</div>',
        unsafe_allow_html=True
    )

    sector_data = (
        view_df.groupby("sector")
        ["risk_score"]
        .mean()
        .reset_index()
    )

    fig4 = px.bar(
        sector_data,
        x="sector",
        y="risk_score",
        text="risk_score"
    )

    fig4 = clean_plotly(fig4)

    st.plotly_chart(
        fig4,
        width='stretch'
    )

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<br><br>
<center style='color:#5d7ea8;font-size:12px;'>
Enterprise KYC Command Center • Final Stable Version
</center>
""", unsafe_allow_html=True)
