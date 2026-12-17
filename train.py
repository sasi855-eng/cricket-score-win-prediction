"""
T20 Match Intelligence: Model Training & Serializing Pipeline
--------------------------------------------------------------
Author: Senior Machine Learning Engineer
Description: Self-contained script to load/generate T20 International data,
             preprocess features, train Model 1 (Score Regressor) and
             Model 2 (Chase Win Classifier), evaluate performance metrics,
             and serialize model pipelines to .pkl files.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    log_loss,
    roc_auc_score
)

# Set random seed for reproducibility
np.random.seed(42)

# Top 10 International T20 Sides
TOP_10_TEAMS = [
    'India', 'Afghanistan', 'Australia', 'England', 'Pakistan',
    'South Africa', 'New Zealand', 'West Indies', 'Sri Lanka', 'Bangladesh'
]

# Major International Cities / Venues
TOP_CITIES = [
    'Dubai', 'London', 'Melbourne', 'Mumbai', 'Sydney',
    'Colombo', 'Johannesburg', 'Lahore', 'Auckland', 'Barbados','Chennai','Kolkata','Oval',
    'Banglore','Hyderabad','Brisbane','Perth','Auckland','Capedown','Durban'
]

def parse_cricsheet_csvs(deliveries_path='all_t20i_deliveries.csv', info_path='_info.csv'):
    """
    Parses Cricsheet CSV files if present.
    Returns: df_1st_innings, df_2nd_innings
    """
    print(f"[*] Searching for CSV files: {deliveries_path} & {info_path}...")
    if not os.path.exists(deliveries_path):
        return None, None

    print(f"[+] Found {deliveries_path}. Parsing raw ball-by-ball data...")
    df_raw = pd.read_csv(deliveries_path, low_memory=False)
    
    col_map = {
        'match_id': 'match_id', 'innings': 'innings', 'ball': 'ball',
        'batting_team': 'batting_team', 'bowling_team': 'bowling_team',
        'city': 'city', 'runs_off_bat': 'runs_off_bat', 'extras': 'extras',
        'is_wicket': 'is_wicket', 'winner': 'winner'
    }
    df = df_raw.rename(columns=col_map)
    
    df = df[df['batting_team'].isin(TOP_10_TEAMS) & df['bowling_team'].isin(TOP_10_TEAMS)].copy()
    
    if 'total_runs' not in df.columns:
        runs_bat = df['runs_off_bat'] if 'runs_off_bat' in df.columns else 0
        extras = df['extras'] if 'extras' in df.columns else 0
        df['total_runs'] = runs_bat + extras

    if os.path.exists(info_path):
        info_df = pd.read_csv(info_path)
        if 'city' in info_df.columns and 'city' not in df.columns:
            df = df.merge(info_df[['match_id', 'city', 'winner']], on='match_id', how='left')

    if 'city' not in df.columns or df['city'].isna().all():
        df['city'] = np.random.choice(TOP_CITIES, size=len(df))

    df['city'] = df['city'].fillna('Dubai')

    df = df.sort_values(by=['match_id', 'innings', 'ball']).reset_index(drop=True)
    
    df['current_score'] = df.groupby(['match_id', 'innings'])['total_runs'].cumsum()
    df['wickets_down'] = df.groupby(['match_id', 'innings'])['is_wicket'].cumsum()
    
    overs = df['ball'].astype(int)
    ball_in_over = ((df['ball'] - overs) * 10).round().astype(int)
    df['balls_bowled'] = (overs * 6) + ball_in_over
    df['balls_left'] = 120 - df['balls_bowled']
    df['wickets_left'] = 10 - df['wickets_down']
    df['crr'] = np.where(df['balls_bowled'] > 0, (df['current_score'] / df['balls_bowled']) * 6, 0)

    # 1st Innings
    df_1st = df[df['innings'] == 1].copy()
    innings1_totals = df_1st.groupby('match_id')['total_runs'].sum().reset_index()
    innings1_totals.rename(columns={'total_runs': 'final_score'}, inplace=True)
    df_1st = df_1st.merge(innings1_totals, on='match_id', how='inner')
    df_1st_filtered = df_1st[df_1st['balls_bowled'] >= 30].copy()

    # 2nd Innings
    df_2nd = df[df['innings'] == 2].copy()
    df_2nd = df_2nd.merge(innings1_totals, on='match_id', how='inner')
    df_2nd['target'] = df_2nd['final_score'] + 1
    df_2nd['runs_needed'] = df_2nd['target'] - df_2nd['current_score']
    df_2nd['wickets_remaining'] = df_2nd['wickets_left']
    df_2nd['rrr'] = np.where(df_2nd['balls_left'] > 0, (df_2nd['runs_needed'] / df_2nd['balls_left']) * 6, 0)
    df_2nd['chasing_team_won'] = (df_2nd['batting_team'] == df_2nd['winner']).astype(int)

    df_2nd_filtered = df_2nd[(df_2nd['runs_needed'] > 0) & (df_2nd['wickets_remaining'] > 0) & (df_2nd['balls_left'] > 0)].copy()

    return df_1st_filtered, df_2nd_filtered


def generate_synthetic_t20_dataset(num_matches=1000):
    """
    Generates realistic historical T20 match ball-by-ball dataset.
    Ensures correct physical & situational relationships:
    - 1st Innings: score progression based on team strength & venue.
    - 2nd Innings: win probability depends logically on CRR vs RRR & Wickets Remaining.
    """
    print(f"[*] Generating realistic synthetic T20 dataset ({num_matches} matches)...")
    
    team_strength = {
        'India': 1.15, 'Australia': 1.12, 'England': 1.10, 'South Africa': 1.05,
        'Pakistan': 1.02, 'New Zealand': 1.04, 'West Indies': 1.00,
        'Sri Lanka': 0.96, 'Afghanistan': 0.94, 'Bangladesh': 0.92
    }

    m1_rows = []
    m2_rows = []

    for match_id in range(1, num_matches + 1):
        team1, team2 = np.random.choice(TOP_10_TEAMS, size=2, replace=False)
        city = np.random.choice(TOP_CITIES)
        
        pitch_factor = np.random.normal(loc=160, scale=22)
        base_1st_score = pitch_factor * (team_strength[team1] / team_strength[team2])
        final_1st_score = int(np.clip(np.random.normal(loc=base_1st_score, scale=16), 95, 240))
        
        # 1st Innings simulation
        balls_sampled = np.sort(np.random.choice(np.arange(30, 120), size=18, replace=False))
        
        for balls_bowled in balls_sampled:
            progress = balls_bowled / 120.0
            balls_left = 120 - balls_bowled
            
            exp_wickets = progress * np.random.uniform(2, 6)
            wickets_down = int(np.clip(exp_wickets + np.random.choice([0, 1, -1]), 0, 9))
            wickets_left = 10 - wickets_down
            
            cur_runs = int(final_1st_score * (progress ** np.random.uniform(0.9, 1.1)))
            cur_runs = min(cur_runs, final_1st_score - 2)
            crr = round((cur_runs / balls_bowled) * 6, 2)
            
            m1_rows.append({
                'match_id': match_id,
                'batting_team': team1,
                'bowling_team': team2,
                'city': city,
                'current_score': cur_runs,
                'balls_bowled': balls_bowled,
                'balls_left': balls_left,
                'wickets_left': wickets_left,
                'crr': crr,
                'final_score': final_1st_score
            })

        # 2nd Innings simulation
        target = final_1st_score + 1
        chase_balls = np.sort(np.random.choice(np.arange(6, 118), size=20, replace=False))
        
        # Determine match outcome probabilistically
        win_margin = (team_strength[team2] - team_strength[team1]) * 20.0 + np.random.normal(0, 15)
        chasing_team_won = 1 if win_margin > 0 else 0

        for balls_bowled in chase_balls:
            progress = balls_bowled / 120.0
            balls_left = 120 - balls_bowled
            
            if chasing_team_won == 1:
                # Successful chase: high scoring rate, fewer wickets lost
                curr_chase_score = int(target * (progress * np.random.uniform(0.98, 1.15)))
                wickets_lost = int(np.clip(progress * np.random.uniform(1.0, 4.0), 0, 7))
            else:
                # Failed chase: lower scoring rate, more wickets lost
                curr_chase_score = int(target * (progress * np.random.uniform(0.65, 0.88)))
                wickets_lost = int(np.clip(progress * np.random.uniform(4.0, 8.0), 1, 9))
            
            curr_chase_score = min(curr_chase_score, target - 1)
            runs_needed = target - curr_chase_score
            wickets_remaining = 10 - wickets_lost
            
            if runs_needed > 0 and wickets_remaining > 0 and balls_left > 0:
                crr = round((curr_chase_score / balls_bowled) * 6, 2)
                rrr = round((runs_needed / balls_left) * 6, 2)
                
                m2_rows.append({
                    'match_id': match_id,
                    'batting_team': team2,
                    'bowling_team': team1,
                    'city': city,
                    'runs_needed': runs_needed,
                    'balls_left': balls_left,
                    'wickets_remaining': wickets_remaining,
                    'crr': crr,
                    'rrr': rrr,
                    'chasing_team_won': chasing_team_won
                })

    df1 = pd.DataFrame(m1_rows)
    df2 = pd.DataFrame(m2_rows)
    print(f"[+] Synthetic data generated: {len(df1)} 1st innings states, {len(df2)} 2nd innings chase states.")
    return df1, df2


def train_model_1(df_1st):
    """
    Trains Model 1 (Regression): 1st Innings Projected Final Score Predictor.
    """
    print("\n==================================================")
    print("      TRAINING MODEL 1: 1st Innings Score Regressor")
    print("==================================================")
    
    features = ['batting_team', 'bowling_team', 'city', 'current_score', 'balls_bowled', 'balls_left', 'wickets_left', 'crr']
    target = 'final_score'

    X = df_1st[features]
    y = df_1st[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    categorical_features = ['batting_team', 'bowling_team', 'city']

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), categorical_features)
        ],
        remainder='passthrough'
    )

    score_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1))
    ])

    score_pipeline.fit(X_train, y_train)

    y_pred = score_pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print(f"[+] Model 1 Metrics:")
    print(f"    - R² Score: {r2:.4f}")
    print(f"    - RMSE:     {rmse:.2f} runs")
    print(f"    - MAE:      {mae:.2f} runs")

    model_path = 'score_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(score_pipeline, f)
    print(f"[+] Exported Model 1 to {model_path}")

    return {
        'r2': round(float(r2), 4),
        'rmse': round(float(rmse), 2),
        'mae': round(float(mae), 2)
    }


def train_model_2(df_2nd):
    """
    Trains Model 2 (Classification): 2nd Innings Live Chase Win Probability Engine.
    """
    print("\n==================================================")
    print("   TRAINING MODEL 2: 2nd Innings Win Classifier")
    print("==================================================")

    features = ['runs_needed', 'balls_left', 'wickets_remaining', 'crr', 'rrr']
    target = 'chasing_team_won'

    X = df_2nd[features]
    y = df_2nd[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    win_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=42))
    ])

    win_pipeline.fit(X_train, y_train)

    y_pred = win_pipeline.predict(X_test)
    y_prob = win_pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    logloss = log_loss(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    print(f"[+] Model 2 Metrics:")
    print(f"    - Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"    - Log-Loss: {logloss:.4f}")
    print(f"    - ROC-AUC:  {auc:.4f}")

    model_path = 'win_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(win_pipeline, f)
    print(f"[+] Exported Model 2 to {model_path}")

    return {
        'accuracy': round(float(acc), 4),
        'log_loss': round(float(logloss), 4),
        'roc_auc': round(float(auc), 4)
    }


def save_metadata(m1_metrics, m2_metrics):
    metadata = {
        'teams': TOP_10_TEAMS,
        'cities': TOP_CITIES,
        'model_1_metrics': m1_metrics,
        'model_2_metrics': m2_metrics
    }
    with open('meta_data.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    print("[+] Saved metadata & metrics to meta_data.json")


def main():
    print("\n--------------------------------------------------")
    print("  T20 Match Intelligence Engine - Model Training ")
    print("--------------------------------------------------")
    
    df_1st, df_2nd = parse_cricsheet_csvs()
    
    if df_1st is None or len(df_1st) == 0:
        df_1st, df_2nd = generate_synthetic_t20_dataset(num_matches=1000)

    m1_metrics = train_model_1(df_1st)
    m2_metrics = train_model_2(df_2nd)
    save_metadata(m1_metrics, m2_metrics)

    print("\n==================================================")
    print("   TRAINING PIPELINE COMPLETED SUCCESSFULLY! ")
    print("==================================================")

if __name__ == '__main__':
    main()
