"""
=================================================================================
 🛡️ FAKE SOCIAL MEDIA ACCOUNT DETECTION SYSTEM
 ---------------------------------------------------------------------------
 Machine Learning + Cybersecurity Based Account Analysis Dashboard.

 A professional Streamlit dashboard that analyzes Instagram-style profile
 and behavioral metrics with a trained Random Forest Classifier to determine
 whether an account is likely FAKE (f) or REAL (r).

 NOTE: This file only upgrades UI / UX / layout / visualizations.
 Model loading logic, prediction logic, and feature order are UNCHANGED.

 Run with:  streamlit run app.py
 Requirements: streamlit, pandas, numpy, scikit-learn, plotly
=================================================================================
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path

# =================================================================================
# PAGE CONFIGURATION
# =================================================================================
st.set_page_config(
    page_title="Fake Account Detector | Cybersecurity AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =================================================================================
# CUSTOM CSS — MODERN CYBERSECURITY GLASSMORPHISM DASHBOARD THEME
# =================================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ---------- Global App Background ---------- */
    .stApp {
        background:
            radial-gradient(circle at 15% 0%, rgba(0,255,200,0.10) 0%, transparent 35%),
            radial-gradient(circle at 85% 20%, rgba(0,184,255,0.10) 0%, transparent 40%),
            linear-gradient(160deg, #060b14 0%, #050a12 45%, #02050a 100%);
        color: #d6f1ff;
    }

    /* Hide default Streamlit chrome for a cleaner dashboard feel */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #07131f 0%, #03070d 100%);
        border-right: 1px solid rgba(0,255,200,0.25);
    }
    section[data-testid="stSidebar"] * {
        color: #c9f9ff !important;
    }
    section[data-testid="stSidebar"] .stRadio > div {
        gap: 4px;
    }
    section[data-testid="stSidebar"] label[data-baseweb="radio"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(0,255,200,0.12);
        border-radius: 10px;
        padding: 10px 12px !important;
        margin-bottom: 4px;
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
        background: rgba(0,255,200,0.08);
        border-color: rgba(0,255,200,0.4);
    }

    /* ---------- Headings ---------- */
    h1, h2, h3, h4 {
        color: #eafffb !important;
        font-family: 'Inter', sans-serif;
        font-weight: 800 !important;
        letter-spacing: -0.3px;
    }
    h2 { border-left: 4px solid #00ffc8; padding-left: 12px; }

    /* ---------- Hero / Glass Banner ---------- */
    .hero-box {
        position: relative;
        background: linear-gradient(135deg, rgba(13,30,48,0.85) 0%, rgba(8,18,28,0.85) 100%);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid rgba(0,255,200,0.35);
        border-radius: 22px;
        padding: 38px 42px;
        box-shadow: 0 8px 32px rgba(0,255,200,0.12), inset 0 1px 0 rgba(255,255,255,0.05);
        margin-bottom: 28px;
        overflow: hidden;
    }
    .hero-box::before {
        content: "";
        position: absolute;
        top: -50%; right: -10%;
        width: 320px; height: 320px;
        background: radial-gradient(circle, rgba(0,255,200,0.18) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(0,255,200,0.12);
        border: 1px solid rgba(0,255,200,0.4);
        color: #00ffc8;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        padding: 5px 14px;
        border-radius: 30px;
        margin-bottom: 16px;
        font-family: 'JetBrains Mono', monospace;
    }
    .hero-title {
        font-size: 40px;
        font-weight: 900;
        background: linear-gradient(90deg, #00ffc8 0%, #00b8ff 60%, #7af0ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 4px;
        letter-spacing: -0.5px;
        line-height: 1.15;
    }
    .hero-subtitle {
        font-size: 17px;
        font-weight: 600;
        color: #7fe3d8;
        margin-bottom: 14px;
    }
    .hero-sub {
        font-size: 15.5px;
        color: #9fc7d8;
        line-height: 1.65;
        max-width: 900px;
    }

    /* ---------- Glass Cards ---------- */
    .glass-card {
        background: rgba(255,255,255,0.035);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(0,255,200,0.18);
        border-radius: 18px;
        padding: 24px 26px;
        margin-bottom: 20px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.25);
        transition: all 0.25s ease;
        height: 100%;
    }
    .glass-card:hover {
        border-color: rgba(0,255,200,0.45);
        transform: translateY(-3px);
        box-shadow: 0 10px 30px rgba(0,255,200,0.10);
    }
    .glass-card h3 {
        font-size: 19px !important;
        margin-bottom: 8px;
    }
    .glass-card p {
        color: #a9c9d6;
        font-size: 14.5px;
        line-height: 1.6;
        margin: 0;
    }

    /* ---------- Stat Pills (Model Stats / Home stats) ---------- */
    .stat-card {
        background: linear-gradient(150deg, rgba(0,255,200,0.08) 0%, rgba(0,184,255,0.04) 100%);
        border: 1px solid rgba(0,255,200,0.25);
        border-radius: 16px;
        padding: 22px 16px;
        text-align: center;
    }
    .stat-value {
        font-size: 30px;
        font-weight: 900;
        color: #00ffc8;
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 2px;
    }
    .stat-label {
        font-size: 12.5px;
        color: #8fb9c9;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }

    /* ---------- Section Group Headers (form sections) ---------- */
    .group-header {
        display: flex;
        align-items: center;
        gap: 10px;
        background: rgba(0,255,200,0.06);
        border-left: 4px solid #00ffc8;
        border-radius: 8px;
        padding: 10px 16px;
        margin: 22px 0 14px 0;
    }
    .group-header span.title {
        font-size: 16.5px;
        font-weight: 800;
        color: #eafffb;
    }
    .group-header span.desc {
        font-size: 12.5px;
        color: #8fb9c9;
    }

    /* ---------- Result Boxes ---------- */
    .result-fake {
        background: linear-gradient(135deg, rgba(58,13,13,0.9) 0%, rgba(20,5,5,0.9) 100%);
        backdrop-filter: blur(10px);
        border: 2px solid #ff4b4b;
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 0 35px rgba(255,75,75,0.30);
    }
    .result-real {
        background: linear-gradient(135deg, rgba(13,58,29,0.9) 0%, rgba(5,20,11,0.9) 100%);
        backdrop-filter: blur(10px);
        border: 2px solid #00ff85;
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 0 35px rgba(0,255,133,0.30);
    }
    .result-text-fake { color: #ff5c5c; font-size: 32px; font-weight: 900; letter-spacing: -0.5px; }
    .result-text-real { color: #00ff95; font-size: 32px; font-weight: 900; letter-spacing: -0.5px; }

    /* ---------- Risk / Trust Badges ---------- */
    .risk-high {
        background-color: rgba(255,75,75,0.14);
        border: 1px solid #ff4b4b; color: #ff7575;
        padding: 7px 20px; border-radius: 30px; font-weight: 800;
        display: inline-block; font-size: 13.5px; letter-spacing: 0.5px;
    }
    .risk-medium {
        background-color: rgba(255,184,77,0.14);
        border: 1px solid #ffb84d; color: #ffc875;
        padding: 7px 20px; border-radius: 30px; font-weight: 800;
        display: inline-block; font-size: 13.5px; letter-spacing: 0.5px;
    }
    .risk-low {
        background-color: rgba(0,255,133,0.14);
        border: 1px solid #00ff85; color: #5dffb0;
        padding: 7px 20px; border-radius: 30px; font-weight: 800;
        display: inline-block; font-size: 13.5px; letter-spacing: 0.5px;
    }

    /* ---------- Recommendation List ---------- */
    .reco-box {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 18px 22px;
        margin-top: 16px;
        text-align: left;
    }
    .reco-box h4 { margin-bottom: 10px !important; font-size: 15px !important; color: #eafffb !important; }
    .reco-box ul { margin: 0; padding-left: 20px; }
    .reco-box li { color: #b7d4de; font-size: 14px; line-height: 1.9; }

    /* ---------- Buttons ---------- */
    .stButton>button {
        background: linear-gradient(135deg, #00ffc8 0%, #00b8ff 100%);
        color: #001018;
        font-weight: 800;
        font-size: 17px;
        border-radius: 12px;
        padding: 14px 0;
        border: none;
        width: 100%;
        box-shadow: 0 4px 20px rgba(0,255,200,0.35);
        transition: all 0.25s ease-in-out;
        letter-spacing: 0.3px;
    }
    .stButton>button:hover {
        transform: translateY(-2px) scale(1.005);
        box-shadow: 0 8px 28px rgba(0,255,200,0.55);
        color: #001018;
    }

    /* ---------- Footer ---------- */
    .footer {
        text-align: center;
        padding: 26px 10px 14px 10px;
        margin-top: 46px;
        border-top: 1px solid rgba(0,255,200,0.25);
        color: #7fd9e8;
    }
    .footer .footer-title { font-size: 15px; font-weight: 700; color: #c9f9ff; margin-bottom: 4px; }
    .footer .footer-sub { font-size: 13px; color: #6fa8b8; margin-bottom: 8px; }
    .footer .footer-org { font-size: 12.5px; color: #4f8696; letter-spacing: 0.4px; }

    /* ---------- Metric Labels ---------- */
    div[data-testid="stMetricValue"] { color: #00ffc8 !important; font-weight: 800 !important; }
    div[data-testid="stMetricLabel"] { color: #8fb9c9 !important; }

    /* Input labels */
    label, .stNumberInput label, .stSlider label {
        color: #c9f9ff !important;
        font-weight: 600 !important;
        font-size: 13.5px !important;
    }

    /* DataFrame */
    [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

    /* Divider tweak */
    hr { border-color: rgba(0,255,200,0.15) !important; }
</style>
""", unsafe_allow_html=True)


# =================================================================================
# LOAD TRAINED MODEL (model.pkl — Random Forest Classifier)
# ⚠️ UNCHANGED — model loading logic must not be modified.
# =================================================================================
@st.cache_resource
def load_model():
    """
    Loads the pre-trained Random Forest Classifier from model.pkl.
    Cached so the model is loaded only once per session.
    """
    model_path = Path("model.pkl")
    if not model_path.exists():
        return None
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


model = load_model()

# =================================================================================
# MODEL / DATASET METADATA (for Model Statistics page & Home stats)
# =================================================================================
MODEL_INFO = {
    "algorithm": "Random Forest Classifier",
    "accuracy": 90.0,
    "dataset_size": 65326,
    "num_features": 17,
    "target_classes": "Fake (f) / Real (r)",
}

# =================================================================================
# FEATURE DEFINITIONS — names, descriptions, tooltips, defaults, grouping
# ⚠️ FEATURE_ORDER (used by the model) is UNCHANGED:
# pos, flw, flg, bl, pic, lin, cl, cz, ni, erl, erc, lt, hc, pr, fo, cs, pi
# =================================================================================
FEATURES = [
    {"key": "pos", "label": "Number of Posts", "help": "Total number of posts uploaded by the account.",
     "placeholder": "e.g. 120", "min": 0, "max": 76200, "default": 30, "step": 1, "type": "int",
     "group": "profile", "purpose": "Indicates content production activity; very low or abnormally high post counts can signal automation."},
    {"key": "flw", "label": "Followers Count", "help": "Total number of followers the account has.",
     "placeholder": "e.g. 1500", "min": 0, "max": 3900000, "default": 338, "step": 1, "type": "int",
     "group": "profile", "purpose": "Fake accounts often have unnaturally low or artificially inflated follower counts."},
    {"key": "flg", "label": "Following Count", "help": "Total number of accounts this profile is following.",
     "placeholder": "e.g. 300", "min": 0, "max": 8800, "default": 995, "step": 1, "type": "int",
     "group": "profile", "purpose": "Bots frequently follow large numbers of accounts to gain reciprocal follows."},
    {"key": "bl", "label": "Bio Length", "help": "Number of characters present in the account's biography/description.",
     "placeholder": "e.g. 45 characters", "min": 0, "max": 555, "default": 32, "step": 1, "type": "int",
     "group": "profile", "purpose": "Genuine users typically write more descriptive bios than automated accounts."},
    {"key": "pic", "label": "Has Profile Picture", "help": "Whether the account has uploaded a profile picture (1 = Yes, 0 = No).",
     "placeholder": "1 = Yes, 0 = No", "min": 0, "max": 1, "default": 1, "step": 1, "type": "int",
     "group": "profile", "purpose": "Missing profile pictures are a strong indicator of low-effort fake accounts."},
    {"key": "lin", "label": "Has External Link", "help": "Whether the bio contains an external link/URL (1 = Yes, 0 = No).",
     "placeholder": "1 = Yes, 0 = No", "min": 0, "max": 1, "default": 0, "step": 1, "type": "int",
     "group": "profile", "purpose": "Spam/promotional bots often include suspicious external links in their bio."},

    {"key": "cl", "label": "Caption Length (Avg)", "help": "Average length of captions used in posts.",
     "placeholder": "e.g. 30 characters", "min": -1, "max": 3644, "default": 46, "step": 1, "type": "int",
     "group": "activity", "purpose": "Short, generic captions are common among automated or low-quality accounts."},
    {"key": "cz", "label": "Caption Zero Count", "help": "Number of posts with empty/zero-length captions.",
     "placeholder": "e.g. 3 posts", "min": 0.0, "max": 1.0, "default": 0.055556, "step": 0.01, "type": "float",
     "group": "activity", "purpose": "A high count of empty captions suggests low engagement effort, common in bots."},
    {"key": "ni", "label": "Numbers In Username", "help": "Count of numeric characters present in the username.",
     "placeholder": "e.g. 4 digits", "min": 0.0, "max": 1.0, "default": 0.059, "step": 0.01, "type": "float",
     "group": "activity", "purpose": "Auto-generated usernames with many digits are a classic bot-account signal."},
    {"key": "erl", "label": "Engagement Rate (Likes)", "help": "Average like-engagement rate relative to follower count (%).",
     "placeholder": "e.g. 2.5%", "min": 0.0, "max": 26650.0, "default": 9.45, "step": 0.1, "type": "float",
     "group": "activity", "purpose": "Unnaturally low or high like-engagement relative to followers signals inauthenticity."},
    {"key": "erc", "label": "Engagement Rate (Comments)", "help": "Average comment-engagement rate relative to follower count (%).",
     "placeholder": "e.g. 0.8%", "min": 0.0, "max": 1009.09, "default": 0.44, "step": 0.1, "type": "float",
     "group": "activity", "purpose": "Comment engagement reflects real community interaction, harder for bots to fake."},
    {"key": "lt", "label": "Location Tag Usage", "help": "Frequency/count of location tags used in posts.",
     "placeholder": "e.g. 10 posts", "min": 0.0, "max": 1.0, "default": 0.0, "step": 0.1, "type": "float",
     "group": "activity", "purpose": "Genuine users tend to tag real-world locations more consistently than bots."},
    {"key": "hc", "label": "Hashtag Count (Avg)", "help": "Average number of hashtags used per post.",
     "placeholder": "e.g. 5 hashtags", "min": 0.0, "max": 30.0, "default": 0.077, "step": 0.1, "type": "float",
     "group": "activity", "purpose": "Excessive hashtag stuffing is frequently used by spam/bot accounts for visibility."},

    {"key": "pr", "label": "Post Regularity", "help": "Consistency/regularity score of posting frequency over time.",
     "placeholder": "0–100 score", "min": 0.0, "max": 20.0, "default": 0.0, "step": 0.1, "type": "float",
     "group": "advanced", "purpose": "Bots often post on rigid, mechanical schedules unlike natural human behavior."},
    {"key": "fo", "label": "Follower To Following Ratio", "help": "Ratio of followers to the number of accounts followed.",
     "placeholder": "e.g. 1.5", "min": 0.0, "max": 58.0, "default": 0.0, "step": 0.1, "type": "float",
     "group": "advanced", "purpose": "Extreme ratios (very high or near-zero) often correlate with inauthentic accounts."},
    {"key": "cs", "label": "Content Similarity Score", "help": "Degree of similarity/repetition across the account's posted content.",
     "placeholder": "0–100 score", "min": 0.0, "max": 1.0, "default": 0.136915, "step": 0.01, "type": "float",
     "group": "advanced", "purpose": "High repetition across posts suggests templated, automated, or scraped content."},
    {"key": "pi", "label": "Profile Information Score", "help": "Composite score representing completeness of profile information.",
     "placeholder": "0–100 score", "min": 0.0, "max": 26786.0, "default": 183.227943, "step": 0.1, "type": "float",
     "group": "advanced", "purpose": "Incomplete profile information is a strong overall signal of fake account setups."},
]

# ⚠️ UNCHANGED — this exact order is what gets passed into the model.
FEATURE_ORDER = [f["key"] for f in FEATURES]

FEATURE_GROUPS = {
    "profile": {"title": "📊 Profile Information", "desc": "Core static attributes of the account profile."},
    "activity": {"title": "📈 Activity Metrics", "desc": "Behavioral signals from posting and engagement activity."},
    "advanced": {"title": "🔍 Advanced Metrics", "desc": "Derived statistical scores used for deeper pattern analysis."},
}

# =================================================================================
# SESSION STATE INITIALIZATION
# =================================================================================
if "page" not in st.session_state:
    st.session_state.page = "🏠 Home"
if "feature_values" not in st.session_state:
    st.session_state.feature_values = {f["key"]: f["default"] for f in FEATURES}
if "prediction_made" not in st.session_state:
    st.session_state.prediction_made = False


# =================================================================================
# SIDEBAR NAVIGATION
# =================================================================================
with st.sidebar:
    st.markdown("## 🛡️ CyberGuard AI")
    st.caption("Account Trust & Safety Console")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠 Home", "🔍 Detect Account", "📊 Feature Guide", "📈 Model Statistics", "ℹ️ About Project"],
        label_visibility="collapsed",
    )
    st.session_state.page = page

    st.markdown("---")
    st.markdown("### ⚙️ Model Status")
    if model is not None:
        st.success("Random Forest Model: **Loaded ✅**")
    else:
        st.error("model.pkl **Not Found** ❌")
        st.caption("Place `model.pkl` in the app directory to enable predictions.")

    st.markdown("---")
    st.caption("🔐 Secured by Machine Learning")
    st.caption("Version 2.0 | Cybersecurity AI Suite")


# =================================================================================
# HERO HEADER (shown on all pages)
# =================================================================================
st.markdown("""
<div class="hero-box">
    <span class="hero-badge">⚡ AI-Powered Trust & Safety</span>
    <div class="hero-title">🛡️ Fake Social Media Account Detection System</div>
    <div class="hero-subtitle">Machine Learning and Cybersecurity Based Account Analysis</div>
    <div class="hero-sub">
        This system analyzes Instagram profile characteristics and behavioral metrics to
        determine whether an account is likely to be <b>Fake</b> or <b>Real</b> using a
        trained <b>Random Forest</b> Machine Learning model.
    </div>
</div>
""", unsafe_allow_html=True)


# =================================================================================
# HELPER FUNCTIONS
# =================================================================================
def get_risk_level(confidence, prediction_label):
    """
    Determine risk level based on prediction and confidence score.
    Returns (risk_text, css_class)
    ⚠️ UNCHANGED — same logic/thresholds as before, only used for display.
    """
    if prediction_label == "Fake":
        if confidence >= 75:
            return "High Risk", "risk-high"
        elif confidence >= 50:
            return "Medium Risk", "risk-medium"
        else:
            return "Low Risk", "risk-low"
    else:
        # Real account — risk reflects uncertainty of the "real" prediction
        if confidence >= 75:
            return "Low Risk", "risk-low"
        elif confidence >= 50:
            return "Medium Risk", "risk-medium"
        else:
            return "High Risk", "risk-high"


def make_gauge(confidence, prediction_label):
    """Creates a Plotly gauge chart for prediction confidence."""
    color = "#ff4b4b" if prediction_label == "Fake" else "#00ff85"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence,
        number={"suffix": "%", "font": {"color": color, "size": 34}},
        title={"text": "Confidence Score", "font": {"size": 14, "color": "#9fc7d8"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#ffffff"},
            "bar": {"color": color},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 2,
            "bordercolor": "#444",
            "steps": [
                {"range": [0, 50], "color": "rgba(255,255,255,0.05)"},
                {"range": [50, 75], "color": "rgba(255,255,255,0.08)"},
                {"range": [75, 100], "color": "rgba(255,255,255,0.12)"},
            ],
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#d6f1ff"},
        height=260,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


def make_risk_meter(confidence, prediction_label):
    """Creates a Plotly risk meter (0=safe, 100=critical risk)."""
    risk_value = confidence if prediction_label == "Fake" else (100 - confidence)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_value,
        number={"suffix": " / 100", "font": {"color": "#eafffb", "size": 28}},
        title={"text": "Risk Meter", "font": {"size": 14, "color": "#9fc7d8"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#ffffff"},
            "bar": {"color": "#ffb84d"},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 2,
            "bordercolor": "#444",
            "steps": [
                {"range": [0, 33], "color": "rgba(0,255,133,0.18)"},
                {"range": [33, 66], "color": "rgba(255,184,77,0.18)"},
                {"range": [66, 100], "color": "rgba(255,75,75,0.18)"},
            ],
            "threshold": {
                "line": {"color": "#ffffff", "width": 3},
                "thickness": 0.8,
                "value": risk_value,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#d6f1ff"},
        height=260,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


def make_feature_contribution_chart(input_dict):
    """
    Creates a horizontal bar chart approximating each feature's contribution,
    using the trained Random Forest's feature_importances_ weighted by the
    submitted (normalized) input values — purely for visual interpretability.
    Falls back to raw feature_importances_ if model doesn't expose them.
    """
    labels = [f["label"] for f in FEATURES]
    keys = FEATURE_ORDER

    if model is not None and hasattr(model, "feature_importances_"):
        importances = np.array(model.feature_importances_, dtype=float)
        if len(importances) != len(keys):
            importances = np.ones(len(keys))
    else:
        importances = np.ones(len(keys))

    # Normalize raw input magnitude per feature range to weight the bars visually
    weighted = []
    for f, imp in zip(FEATURES, importances):
        span = (f["max"] - f["min"]) or 1
        norm_val = (input_dict.get(f["key"], f["default"]) - f["min"]) / span
        weighted.append(imp * (0.5 + norm_val))  # blend importance with input magnitude

    weighted = np.array(weighted)
    order = np.argsort(weighted)
    labels_sorted = [labels[i] for i in order]
    values_sorted = weighted[order]

    fig = go.Figure(go.Bar(
        x=values_sorted,
        y=labels_sorted,
        orientation="h",
        marker=dict(
            color=values_sorted,
            colorscale=[[0, "#00b8ff"], [1, "#00ffc8"]],
            line=dict(width=0),
        ),
    ))
    fig.update_layout(
        title={"text": "Feature Contribution (Model Importance × Input Signal)", "font": {"size": 14, "color": "#9fc7d8"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#d6f1ff", "size": 11},
        height=480,
        margin=dict(l=10, r=20, t=50, b=10),
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title="Relative Influence"),
        yaxis=dict(showgrid=False),
    )
    return fig


def predict_account(input_dict):
    """
    Runs the loaded Random Forest model on the given feature dictionary.
    Returns (label_str, confidence_pct, raw_prediction)
    ⚠️ UNCHANGED — exact same prediction logic as the original app.
    """
    input_df = pd.DataFrame([input_dict], columns=FEATURE_ORDER)
    raw_pred = model.predict(input_df)[0]

    # Get confidence from predict_proba if available
    confidence = 50.0
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        classes = list(model.classes_)
        try:
            idx = classes.index(raw_pred)
            confidence = float(proba[idx]) * 100
        except ValueError:
            confidence = float(np.max(proba)) * 100

    label_str = "Fake" if str(raw_pred).lower() in ["f", "fake", "1"] else "Real"
    return label_str, confidence, raw_pred


# =================================================================================
# PAGE: HOME
# =================================================================================
if st.session_state.page == "🏠 Home":

    # --- Statistics Strip ---
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{MODEL_INFO['dataset_size']:,}</div>
        <div class="stat-label">Accounts Analyzed</div></div>""", unsafe_allow_html=True)
    with s2:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{MODEL_INFO['num_features']}</div>
        <div class="stat-label">Behavioral Features</div></div>""", unsafe_allow_html=True)
    with s3:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{MODEL_INFO['accuracy']:.0f}%</div>
        <div class="stat-label">Model Accuracy</div></div>""", unsafe_allow_html=True)
    with s4:
        st.markdown("""<div class="stat-card"><div class="stat-value" style="font-size:20px;">Random Forest</div>
        <div class="stat-label">Classifier Model</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Feature Cards ---
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class="glass-card">
            <h3>🤖 Machine Learning Detection</h3>
            <p>Powered by a trained <b>Random Forest Classifier</b> evaluating 17 behavioral
            and profile-based signals extracted from each account.</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="glass-card">
            <h3>🔐 Cybersecurity Analysis</h3>
            <p>Helps identify bot networks, spam accounts, and fraudulent profiles
            before they cause platform or community harm.</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="glass-card">
            <h3>📈 Behavioral Metrics</h3>
            <p>Analyzes posting patterns, engagement rates, content similarity,
            and profile completeness for deeper authenticity signals.</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class="glass-card">
            <h3>🎯 High Accuracy Prediction</h3>
            <p>Trained and validated on <b>65,326</b> real-world account records,
            achieving approximately <b>90% accuracy</b>.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🚦 How It Works")
    st.markdown("""
    <div class="glass-card">
        <ol style="color:#b7d4de; line-height:2;">
            <li><b>Input</b> — Enter the 17 profile/behavioral features of the target account.</li>
            <li><b>Analyze</b> — The trained Random Forest model processes the feature vector.</li>
            <li><b>Predict</b> — The system classifies the account as <b>🚨 Fake</b> or <b>✅ Real</b>.</li>
            <li><b>Assess Risk</b> — A confidence score, risk/trust level, and recommendations are displayed.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    st.info("👉 Use the sidebar to navigate to **🔍 Detect Account** to run a live analysis.")


# =================================================================================
# PAGE: DETECT ACCOUNT (Main Prediction Interface)
# =================================================================================
elif st.session_state.page == "🔍 Detect Account":
    st.markdown("## 🔍 Account Feature Analysis")
    st.markdown("Fill in the account's profile and behavioral attributes below, grouped by category, then click **Analyze Account**.")

    with st.form("prediction_form"):
        input_values = {}

        for group_key, group_meta in FEATURE_GROUPS.items():
            st.markdown(f"""
            <div class="group-header">
                <span class="title">{group_meta['title']}</span>
                <span class="desc">— {group_meta['desc']}</span>
            </div>
            """, unsafe_allow_html=True)

            group_features = [f for f in FEATURES if f["group"] == group_key]
            cols = st.columns(3)

            for i, feat in enumerate(group_features):
                col = cols[i % 3]
                with col:
                    if feat["type"] == "int":
                        val = st.number_input(
                            label=f"{feat['label']}  ·  `{feat['key']}`",
                            min_value=int(feat["min"]),
                            max_value=int(feat["max"]),
                            value=int(feat["default"]),
                            step=int(feat["step"]),
                            help=f"{feat['help']}  📌 Placeholder: {feat['placeholder']}",
                            key=f"input_{feat['key']}",
                        )
                    else:
                        val = st.number_input(
                            label=f"{feat['label']}  ·  `{feat['key']}`",
                            min_value=float(feat["min"]),
                            max_value=float(feat["max"]),
                            value=float(feat["default"]),
                            step=float(feat["step"]),
                            help=f"{feat['help']}  📌 Placeholder: {feat['placeholder']}",
                            key=f"input_{feat['key']}",
                        )
                    input_values[feat["key"]] = val

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🚀 Analyze Account")

    if submitted:
        if model is None:
            st.error("⚠️ Cannot run prediction — `model.pkl` was not found. "
                      "Please place the trained model file in the app's working directory.")
        else:
            try:
                with st.spinner("🔎 Analyzing account behavior patterns... running Random Forest inference..."):
                    label, confidence, raw_pred = predict_account(input_values)
                    risk_text, risk_class = get_risk_level(confidence, label)

                st.markdown("---")
                st.markdown("## 📋 Detection Result")

                res_col1, res_col2 = st.columns([1.3, 1])

                with res_col1:
                    if label == "Fake":
                        st.markdown(f"""
                        <div class="result-fake">
                            <div class="result-text-fake">🚨 FAKE ACCOUNT DETECTED</div>
                            <p style="color:#ffaaaa; margin-top:10px;">
                                This account exhibits behavioral patterns strongly
                                associated with fake, bot, or fraudulent profiles.
                            </p>
                            <span class="{risk_class}">⚠️ RISK LEVEL: {risk_text.upper()}</span>
                            <div class="reco-box">
                                <h4>🛠️ Recommended Actions</h4>
                                <ul>
                                    <li>Verify profile activity manually before trusting interactions</li>
                                    <li>Check follower quality and growth pattern for anomalies</li>
                                    <li>Review engagement authenticity (likes/comments ratio)</li>
                                    <li>Investigate posting behavior and content originality</li>
                                </ul>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="result-real">
                            <div class="result-text-real">✅ AUTHENTIC ACCOUNT</div>
                            <p style="color:#aaffcc; margin-top:10px;">
                                This account's profile and behavioral patterns are
                                consistent with a genuine, authentic user.
                            </p>
                            <span class="{risk_class}">🛡️ TRUST LEVEL: {risk_text.replace('Risk','Trust').upper()}</span>
                            <div class="reco-box">
                                <h4>✅ Assessment Notes</h4>
                                <ul>
                                    <li>Account appears authentic based on behavioral analysis</li>
                                    <li>Engagement patterns look normal and human-like</li>
                                    <li>Profile information is consistent and complete</li>
                                </ul>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Prediction", label)
                    m2.metric("Confidence", f"{confidence:.2f}%")
                    m3.metric("Risk Level" if label == "Fake" else "Trust Level", risk_text)

                with res_col2:
                    st.plotly_chart(make_gauge(confidence, label), use_container_width=True)
                    st.plotly_chart(make_risk_meter(confidence, label), use_container_width=True)

                st.markdown("### 📊 Feature Contribution Analysis")
                st.plotly_chart(make_feature_contribution_chart(input_values), use_container_width=True)

                with st.expander("🧬 View Submitted Feature Vector"):
                    st.dataframe(
                        pd.DataFrame([input_values]).T.rename(columns={0: "Value"}),
                        use_container_width=True,
                    )

            except Exception as e:
                st.error(f"⚠️ An error occurred while generating the prediction: `{e}`")
                st.caption("Ensure model.pkl was trained on a feature set matching: "
                           + ", ".join(FEATURE_ORDER))


# =================================================================================
# PAGE: FEATURE GUIDE
# =================================================================================
elif st.session_state.page == "📊 Feature Guide":
    st.markdown("## 📊 Feature Dictionary")
    st.markdown("Complete description of all 17 features used by the model to detect fake accounts, grouped by category.")

    for group_key, group_meta in FEATURE_GROUPS.items():
        st.markdown(f"""
        <div class="group-header">
            <span class="title">{group_meta['title']}</span>
            <span class="desc">— {group_meta['desc']}</span>
        </div>
        """, unsafe_allow_html=True)

        group_features = [f for f in FEATURES if f["group"] == group_key]
        feat_df = pd.DataFrame([
            {"Code": f["key"], "Feature Name": f["label"], "Description": f["help"], "Purpose": f["purpose"]}
            for f in group_features
        ])
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="glass-card">
        <h4>🎯 Target Variable</h4>
        <ul style="color:#b7d4de;">
            <li><b>f</b> → Fake Account 🚨</li>
            <li><b>r</b> → Real Account ✅</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


# =================================================================================
# PAGE: MODEL STATISTICS
# =================================================================================
elif st.session_state.page == "📈 Model Statistics":
    st.markdown("## 📈 Model Statistics")
    st.markdown("Performance and training details of the deployed Random Forest Classifier.")

    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        st.markdown("""<div class="stat-card"><div class="stat-value" style="font-size:18px;">Random Forest</div>
        <div class="stat-label">Model Type</div></div>""", unsafe_allow_html=True)
    with s2:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{MODEL_INFO['accuracy']:.0f}%</div>
        <div class="stat-label">Accuracy</div></div>""", unsafe_allow_html=True)
    with s3:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{MODEL_INFO['dataset_size']:,}</div>
        <div class="stat-label">Dataset Size</div></div>""", unsafe_allow_html=True)
    with s4:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{MODEL_INFO['num_features']}</div>
        <div class="stat-label">Features Used</div></div>""", unsafe_allow_html=True)
    with s5:
        st.markdown("""<div class="stat-card"><div class="stat-value" style="font-size:16px;">Fake / Real</div>
        <div class="stat-label">Target Classes</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="glass-card">
            <h3>🧠 Model Configuration</h3>
            <p>
            <b>Algorithm:</b> Random Forest Classifier<br>
            <b>Model File:</b> <code>model.pkl</code> (loaded via Python <code>pickle</code>)<br>
            <b>Accuracy:</b> ~90% on held-out test data<br>
            <b>Input Features:</b> 17 behavioral &amp; profile metrics<br>
            <b>Output Classes:</b> <code>f</code> = Fake, <code>r</code> = Real
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="glass-card">
            <h3>📦 Dataset Overview</h3>
            <p>
            <b>Total Records:</b> 65,326 social media accounts<br>
            <b>Feature Count:</b> 17 numeric/behavioral attributes<br>
            <b>Classes:</b> Fake Account (f) / Real Account (r)<br>
            <b>Source Style:</b> Instagram-style profile &amp; activity data
            </p>
        </div>
        """, unsafe_allow_html=True)

    if model is not None and hasattr(model, "feature_importances_"):
        st.markdown("### 🌲 Random Forest — Global Feature Importance")
        importances = np.array(model.feature_importances_, dtype=float)
        labels = [f["label"] for f in FEATURES]
        order = np.argsort(importances)
        fig = go.Figure(go.Bar(
            x=importances[order],
            y=[labels[i] for i in order],
            orientation="h",
            marker=dict(color=importances[order], colorscale=[[0, "#00b8ff"], [1, "#00ffc8"]]),
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#d6f1ff", "size": 11},
            height=500,
            margin=dict(l=10, r=20, t=20, b=10),
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title="Importance"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("ℹ️ Load `model.pkl` to view live feature importance extracted directly from the trained Random Forest.")


# =================================================================================
# PAGE: ABOUT PROJECT
# =================================================================================
elif st.session_state.page == "ℹ️ About Project":
    st.markdown("## ℹ️ About This Project")

    st.markdown("""
    <div class="glass-card">
        <h3>🎯 Problem Statement</h3>
        <p>Fake and bot social media accounts are widely used for spam distribution, phishing
        campaigns, disinformation, follower fraud, and social engineering attacks. Manually
        identifying these accounts at scale is impractical, creating a need for automated,
        data-driven detection systems.</p>
    </div>

    <div class="glass-card">
        <h3>🎯 Objectives</h3>
        <p>To build an intelligent, ML-powered cybersecurity tool capable of detecting fake,
        bot, or fraudulent social media accounts based on quantifiable behavioral and
        profile-based signals — helping reduce platform abuse, misinformation, and
        social engineering risks.</p>
    </div>

    <div class="glass-card">
        <h3>📦 Dataset Information</h3>
        <p>
        <b>Total Records:</b> 65,326 accounts<br>
        <b>Features:</b> 17 profile and behavioral attributes<br>
        <b>Target Classes:</b> <code>f</code> = Fake Account, <code>r</code> = Real Account
        </p>
    </div>

    <div class="glass-card">
        <h3>🔄 Machine Learning Workflow</h3>
        <p>
        1. Data Collection &amp; Cleaning → 2. Feature Engineering (17 behavioral metrics) →
        3. Train/Test Split → 4. Model Training (Random Forest) → 5. Evaluation (~90% Accuracy) →
        6. Model Serialization (<code>model.pkl</code>) → 7. Deployment via Streamlit Dashboard
        </p>
    </div>

    <div class="glass-card">
        <h3>🧠 Algorithm Used</h3>
        <p>A <b>Random Forest Classifier</b> — an ensemble of decision trees that aggregates
        predictions via majority voting, chosen for its robustness to noisy features,
        resistance to overfitting, and strong performance on structured/tabular data such
        as this dataset.</p>
    </div>

    <div class="glass-card">
        <h3>🚀 Future Scope</h3>
        <p>
        • Incorporate deep learning (e.g. profile image / text analysis)<br>
        • Real-time API integration with live social media platforms<br>
        • Expand to multi-platform detection (Twitter/X, Facebook, TikTok)<br>
        • Continuous model retraining with feedback loops<br>
        • Explainable AI (SHAP/LIME) for transparent decision reasoning
        </p>
    </div>

    <div class="glass-card">
        <h3>🧰 Tech Stack</h3>
        <p>
        Python · Scikit-learn (Random Forest) · Streamlit (Web Dashboard) ·
        Plotly (Visual Analytics) · Pandas / NumPy (Data Handling)
        </p>
    </div>
    """, unsafe_allow_html=True)


# =================================================================================
# FOOTER
# =================================================================================
st.markdown("""
<div class="footer">
    <div class="footer-title">🛡️ Fake Social Media Account Detection System</div>
    <div class="footer-sub">Developed using Machine Learning and Cybersecurity Techniques</div>
    <div class="footer-org">KL University &nbsp;|&nbsp; B.Tech CSE (Cybersecurity)</div>
</div>
""", unsafe_allow_html=True)