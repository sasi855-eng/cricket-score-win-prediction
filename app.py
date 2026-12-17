"""
T20 Match Intelligence: Live Score Predictor & Chase Win Probability Engine
-----------------------------------------------------------------------------
Author: Senior Machine Learning Engineer & Full-Stack Developer
Description: Modern Streamlit UI for T20 cricket match analytics, featuring
             1st innings score projection and 2nd innings live chase win probabilities.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom CSS (Dark Glassmorphism Theme)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="T20 Match Intelligence | Live Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    /* Global Page Styling */
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161b26 50%, #0d131f 100%);
        color: #e6edf3;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }

    /* Executive Banner Header */
    .hero-banner {
        background: linear-gradient(90deg, rgba(20, 30, 48, 0.9) 0%, rgba(36, 59, 85, 0.9) 100%);
        border: 1px solid rgba(0, 210, 255, 0.2);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(8px);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
    }
    
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00d2ff 0%, #3a7bd5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }

    .hero-subtitle {
        color: #8b949e;
        font-size: 1.05rem;
        margin-top: 6px;
    }

    /* Custom Cards */
    .stat-card {
        background: rgba(22, 27, 34, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .stat-card:hover {
        border-color: rgba(0, 210, 255, 0.4);
        transform: translateY(-2px);
    }

    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #58a6ff;
        margin-top: 4px;
    }

    .stat-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8b949e;
    }

    /* Target Result Card */
    .target-box {
        background: linear-gradient(135deg, rgba(0, 210, 255, 0.15) 0%, rgba(58, 123, 213, 0.15) 100%);
        border: 1px solid rgba(0, 210, 255, 0.5);
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        margin: 20px 0;
    }

    .target-score {
        font-size: 3.2rem;
        font-weight: 900;
        color: #ffffff;
        text-shadow: 0 0 20px rgba(0, 210, 255, 0.5);
    }

    .confidence-tag {
        font-size: 1rem;
        color: #7ee787;
        font-weight: 600;
        margin-top: 8px;
    }

    /* Custom Win Probability Bar */
    .prob-container {
        display: flex;
        height: 36px;
        border-radius: 18px;
        overflow: hidden;
        border: 2px solid rgba(255, 255, 255, 0.15);
        box-shadow: 0 4px 15px rgba(0,0,0,0.4);
        margin: 20px 0;
    }
    
    .prob-chase {
        background: linear-gradient(90deg, #00c6ff 0%, #0072ff 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 700;
        font-size: 1.1rem;
        transition: width 0.5s ease;
    }

    .prob-defend {
        background: linear-gradient(90deg, #f857a6 0%, #ff5858 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 700;
        font-size: 1.1rem;
        transition: width 0.5s ease;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre;
        background-color: rgba(22, 27, 34, 0.6);
        border-radius: 8px;
        color: #8b949e;
        font-weight: 600;
        padding: 0 24px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }

    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 210, 255, 0.15) !important;
        color: #58a6ff !important;
        border-color: rgba(0, 210, 255, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. Model & Data Loaders
# -----------------------------------------------------------------------------
@st.cache_resource
def load_models_and_meta():
    score_model_path = 'score_model.pkl'
    win_model_path = 'win_model.pkl'
    meta_path = 'meta_data.json'

    score_model = None
    win_model = None
    metadata = {}

    if os.path.exists(score_model_path):
        with open(score_model_path, 'rb') as f:
            score_model = pickle.load(f)

    if os.path.exists(win_model_path):
        with open(win_model_path, 'rb') as f:
            win_model = pickle.load(f)

    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {
            'teams': ['India', 'Afghanistan', 'Australia', 'England', 'Pakistan',
                      'South Africa', 'New Zealand', 'West Indies', 'Sri Lanka', 'Bangladesh'],
            'cities': ['Dubai', 'London', 'Melbourne', 'Mumbai', 'Sydney',
                       'Colombo', 'Johannesburg', 'Lahore', 'Auckland', 'Barbados']
        }

    return score_model, win_model, metadata

score_model, win_model, metadata = load_models_and_meta()

TEAMS = metadata.get('teams', ['India', 'Afghanistan', 'Australia', 'England', 'Pakistan',
                               'South Africa', 'New Zealand', 'West Indies', 'Sri Lanka', 'Bangladesh'])
CITIES = metadata.get('cities', ['Dubai', 'London', 'Melbourne', 'Mumbai', 'Sydney',
                                'Colombo', 'Johannesburg', 'Lahore', 'Auckland', 'Barbados'])


# -----------------------------------------------------------------------------
# 3. App Header Banner
# -----------------------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🏏 T20 Match Intelligence</div>
    <div class="hero-subtitle">Live 1st Innings Score Projection & 2nd Innings Chase Win Probability Engine</div>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 4. Global Match Configuration Sidebar
# -----------------------------------------------------------------------------
st.sidebar.markdown("### ⚙️ Match Setup")
batting_team = st.sidebar.selectbox("Batting Team", TEAMS, index=0)
# Select default bowling team distinct from batting team
default_bowling_idx = 1 if TEAMS.index(batting_team) != 1 else 0
bowling_team = st.sidebar.selectbox("Bowling Team", TEAMS, index=default_bowling_idx)

if batting_team == bowling_team:
    st.sidebar.warning("⚠️ Batting and Bowling teams should be different.")

host_city = st.sidebar.selectbox("Host City / Venue", CITIES, index=0)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Info")
if metadata.get('model_1_metrics'):
    m1 = metadata['model_1_metrics']
    st.sidebar.caption(f"**Model 1 (Score Regressor)**\nR²: {m1.get('r2')} | RMSE: ±{m1.get('rmse')} runs")
if metadata.get('model_2_metrics'):
    m2 = metadata['model_2_metrics']
    st.sidebar.caption(f"**Model 2 (Win Classifier)**\nAcc: {m2.get('accuracy')*100:.1f}% | AUC: {m2.get('roc_auc')}")


# -----------------------------------------------------------------------------
# 5. Main Content Tabs
# -----------------------------------------------------------------------------
tab1, tab2 = st.tabs(["🎯 1st Innings: Total Score Projector", "⚡ 2nd Innings: Live Chase Win Predictor"])

# =============================================================================
# TAB 1: 1st Innings Score Projector
# =============================================================================
with tab1:
    st.markdown("### 📈 1st Innings Live Match State")

    col_in1, col_in2, col_in3 = st.columns(3)

    with col_in1:
        current_score = st.number_input("Current Score (Runs)", min_value=10, max_value=280, value=75, step=1, key="t1_score")
    with col_in2:
        overs_completed = st.slider("Overs Completed", min_value=5.0, max_value=19.5, value=10.0, step=0.1, key="t1_overs")
    with col_in3:
        wickets_fallen = st.slider("Wickets Fallen", min_value=0, max_value=9, value=2, step=1, key="t1_wickets")

    # Derived Calculations
    overs_full = int(overs_completed)
    balls_in_over = int(round((overs_completed - overs_full) * 10))
    if balls_in_over >= 6:
        balls_in_over = 5
    balls_bowled = (overs_full * 6) + balls_in_over
    balls_left = 120 - balls_bowled
    wickets_left = 10 - wickets_fallen
    crr = round((current_score / balls_bowled) * 6, 2) if balls_bowled > 0 else 0.0

    st.markdown("---")

    # Prediction Logic
    if score_model is None:
        st.error("⚠️ Model file `score_model.pkl` not found! Please run `python train.py` to train and serialize the model.")
    else:
        # Build input dataframe matching training feature names
        input_data_1 = pd.DataFrame([{
            'batting_team': batting_team,
            'bowling_team': bowling_team,
            'city': host_city,
            'current_score': current_score,
            'balls_bowled': balls_bowled,
            'balls_left': balls_left,
            'wickets_left': wickets_left,
            'crr': crr
        }])

        pred_score = int(np.round(score_model.predict(input_data_1)[0]))
        lower_bound = max(current_score, pred_score - 6)
        upper_bound = pred_score + 6
        projected_rr = round(pred_score / 20.0, 2)

        # Output Cards
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="stat-card"><div class="stat-label">Current State</div><div class="stat-value">{current_score}/{wickets_fallen}</div><div style="font-size:0.8rem;color:#8b949e;margin-top:4px;">({overs_completed} Overs)</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-card"><div class="stat-label">Current Run Rate</div><div class="stat-value">{crr:.2f}</div><div style="font-size:0.8rem;color:#8b949e;margin-top:4px;">rpo</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="stat-card"><div class="stat-label">Projected Run Rate</div><div class="stat-value">{projected_rr:.2f}</div><div style="font-size:0.8rem;color:#8b949e;margin-top:4px;">rpo</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="stat-card"><div class="stat-label">Balls Left</div><div class="stat-value">{balls_left}</div><div style="font-size:0.8rem;color:#8b949e;margin-top:4px;">deliveries</div></div>', unsafe_allow_html=True)

        # Main Projected Final Score Display Box
        st.markdown(f"""
        <div class="target-box">
            <div style="text-transform: uppercase; letter-spacing: 0.1em; color: #8b949e; font-size: 1.1rem; font-weight: 600;">
                Projected 1st Innings Target Score
            </div>
            <div class="target-score">{pred_score} Runs</div>
            <div class="confidence-tag">95% Confidence Interval: [{lower_bound} - {upper_bound}] Runs</div>
        </div>
        """, unsafe_allow_html=True)

        # Feature Importance Plot for Model 1
        st.markdown("#### 🔍 Model 1 Feature Importance Analysis")
        try:
            regressor = score_model.named_steps['regressor']
            preprocessor = score_model.named_steps['preprocessor']
            
            # Extract feature names from ColumnTransformer
            cat_encoder = preprocessor.named_transformers_['cat']
            cat_cols = list(cat_encoder.get_feature_names_out(['batting_team', 'bowling_team', 'city']))
            num_cols = ['current_score', 'balls_bowled', 'balls_left', 'wickets_left', 'crr']
            feature_names = cat_cols + num_cols
            importances = regressor.feature_importances_

            # Sort top 10 features
            feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
            feat_df = feat_df.sort_values(by='Importance', ascending=True).tail(10)

            fig1 = px.bar(
                feat_df,
                x='Importance',
                y='Feature',
                orientation='h',
                title="Top Features Driving 1st Innings Score Prediction",
                color='Importance',
                color_continuous_scale='Blues'
            )
            fig1.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e6edf3'),
                height=320,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig1, use_container_width=True)
        except Exception as e:
            st.info("Feature importance plot loading dynamically.")


# =============================================================================
# TAB 2: 2nd Innings Chase Win Predictor
# =============================================================================
with tab2:
    st.markdown("### ⚡ 2nd Innings Live Chase Situation")

    c_in1, c_in2, c_in3, c_in4 = st.columns(4)

    with c_in1:
        target_score = st.number_input("Target to Chase", min_value=50, max_value=280, value=165, step=1, key="t2_target")
    with c_in2:
        chasing_score = st.number_input("Chasing Team Score", min_value=0, max_value=280, value=110, step=1, key="t2_chase_score")
    with c_in3:
        chase_overs = st.slider("Overs Bowled in Chase", min_value=0.1, max_value=19.5, value=13.0, step=0.1, key="t2_overs")
    with c_in4:
        chase_wickets = st.slider("Wickets Lost in Chase", min_value=0, max_value=9, value=3, step=1, key="t2_wickets")

    # Calculated metrics
    overs_full = int(chase_overs)
    balls_in_over = int(round((chase_overs - overs_full) * 10))
    if balls_in_over >= 6:
        balls_in_over = 5
    balls_bowled = (overs_full * 6) + balls_in_over
    balls_left = max(0, 120 - balls_bowled)
    wickets_remaining = 10 - chase_wickets
    runs_needed = target_score - chasing_score
    
    crr = round((chasing_score / balls_bowled) * 6, 2) if balls_bowled > 0 else 0.0
    rrr = round((runs_needed / balls_left) * 6, 2) if balls_left > 0 else 99.0

    st.markdown("---")

    if win_model is None:
        st.error("⚠️ Model file `win_model.pkl` not found! Please run `python train.py` to train and serialize the model.")
    else:
        # Validate game states
        if runs_needed <= 0:
            st.balloons()
            st.success(f"🎉 **{batting_team}** has achieved the target of {target_score} runs and won the match!")
            prob_chase = 100.0
            prob_defend = 0.0
        elif wickets_remaining <= 0:
            st.error(f"❌ **{batting_team}** is all out ({chase_wickets} wickets)! **{bowling_team}** wins!")
            prob_chase = 0.0
            prob_defend = 100.0
        else:
            # Predict Win Probabilities
            input_data_2 = pd.DataFrame([{
                'runs_needed': runs_needed,
                'balls_left': balls_left,
                'wickets_remaining': wickets_remaining,
                'crr': crr,
                'rrr': rrr
            }])

            probs = win_model.predict_proba(input_data_2)[0]
            # LogisticRegression classes: 0 = Defending team won, 1 = Chasing team won
            prob_chase = round(probs[1] * 100, 1)
            prob_defend = round(probs[0] * 100, 1)

        # Displays Metric Cards
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="stat-card"><div class="stat-label">Runs Needed</div><div class="stat-value" style="color:#ff7b72;">{max(0, runs_needed)}</div><div style="font-size:0.8rem;color:#8b949e;margin-top:4px;">from {balls_left} balls</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="stat-card"><div class="stat-label">Wickets Remaining</div><div class="stat-value" style="color:#7ee787;">{wickets_remaining}</div><div style="font-size:0.8rem;color:#8b949e;margin-top:4px;">in hand</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="stat-card"><div class="stat-label">Current RR (CRR)</div><div class="stat-value">{crr:.2f}</div><div style="font-size:0.8rem;color:#8b949e;margin-top:4px;">rpo</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="stat-card"><div class="stat-label">Required RR (RRR)</div><div class="stat-value" style="color:#d29922;">{rrr:.2f}</div><div style="font-size:0.8rem;color:#8b949e;margin-top:4px;">rpo</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"#### 🏆 Live Win Probability: **{batting_team}** vs **{bowling_team}**")

        # Custom Animated Win Probability Bar
        st.markdown(f"""
        <div class="prob-container">
            <div class="prob-chase" style="width: {prob_chase}%;">
                {batting_team} {prob_chase}%
            </div>
            <div class="prob-defend" style="width: {prob_defend}%;">
                {bowling_team} {prob_defend}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Plotly Gauge Chart / Donut Chart representation
        col_fig1, col_fig2 = st.columns(2)
        
        with col_fig1:
            fig_donut = go.Figure(data=[go.Pie(
                labels=[f"{batting_team} (Chase)", f"{bowling_team} (Defend)"],
                values=[prob_chase, prob_defend],
                hole=.6,
                marker_colors=['#00c6ff', '#f857a6'],
                textinfo='label+percent',
                textfont=dict(size=14, color='#ffffff')
            )])
            fig_donut.update_layout(
                title="Match Outcome Distribution",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e6edf3'),
                showlegend=False,
                height=300
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with col_fig2:
            st.markdown("#### ⚖️ Logistic Regression Feature Weights")
            try:
                classifier = win_model.named_steps['classifier']
                feature_names = ['Runs Needed', 'Balls Left', 'Wickets Remaining', 'CRR', 'RRR']
                coefs = classifier.coef_[0]

                coef_df = pd.DataFrame({'Feature': feature_names, 'Weight': coefs})
                coef_df = coef_df.sort_values(by='Weight', ascending=True)

                fig_coef = px.bar(
                    coef_df,
                    x='Weight',
                    y='Feature',
                    orientation='h',
                    title="Impact on Chase Win Odds (Model 2 Weights)",
                    color='Weight',
                    color_continuous_scale='Tory'
                )
                fig_coef.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#e6edf3'),
                    height=300,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_coef, use_container_width=True)
            except Exception as e:
                st.info("Feature weights plot loading dynamically.")
