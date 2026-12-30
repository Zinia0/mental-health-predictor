"""
Mental Health Score Predictor - ML Training Script
===================================================
Author: AI & ML Engineering Team
Project: Student Social Media and Mental Health Impact Modeling
"""

import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Top countries used in Feature Engineering
TOP_COUNTRIES = ['India', 'USA', 'Canada', 'Australia', 'UK', 'Germany', 'Mexico', 'Turkey', 'France', 'Spain']

def group_country(country_name: str) -> str:
    """Group less frequent countries into 'Other' category to improve generalization."""
    if country_name in TOP_COUNTRIES:
        return country_name
    return 'Other'

def train_and_export_model(csv_path: str, output_model_path: str):
    """Loads CSV, applies feature transformations, trains RandomForest pipeline, and exports PKL."""
    print(f"--> Loading dataset from: {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at path: {csv_path}")

    df = pd.read_csv(csv_path)

    # 1. Feature Engineering
    df['grouped_country'] = df['Country'].apply(group_country)

    # 2. Define Feature Categories
    df_skew = ['Study_Hours']
    df_n = ['Age', 'Avg_Daily_Usage_Hours', 'Daily_Unlocks', 'Physical_Activity_Hours', 'Sleep_Hours_Per_Night']
    df_ord = ['Stress_Level']
    df_oneon = ['Gender', 'grouped_country', 'Purpose_Of_Use', 'Academic_Level', 'Most_Used_Platform']

    featured_cols = df_skew + df_n + df_ord + df_oneon
    X = df[featured_cols]
    y = df['Mental_Health_Score']

    # 3. Train-Test Split (70% Train, 30% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 4. Pipelines for Preprocessing
    skew_pipeline = Pipeline(steps=[
        ('log_transform', FunctionTransformer(np.log1p, validate=False)),
        ('scale', StandardScaler())
    ])

    num_pipeline = Pipeline(steps=[
        ('scale', StandardScaler())
    ])

    ord_pipeline = Pipeline(steps=[
        ('encode', OrdinalEncoder(categories=[['Low', 'Medium', 'High', 'Very High']], 
                                 handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    onehot_pipeline = Pipeline(steps=[
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("Skewed_pipeline", skew_pipeline, df_skew),
        ("Plain_Numeric", num_pipeline, df_n),
        ("Ordinal", ord_pipeline, df_ord),
        ("Onehot", onehot_pipeline, df_oneon)
    ])

    # 5. Full Pipeline Construction
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('rf_model', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    # 6. Fit Model Pipeline
    print("--> Fitting Machine Learning Pipeline...")
    model_pipeline.fit(X_train, y_train)

    # 7. Evaluate Metrics
    y_train_pred = model_pipeline.predict(X_train)
    y_test_pred = model_pipeline.predict(X_test)

    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    mae = mean_absolute_error(y_test, y_test_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    print("\n=================== MODEL EVALUATION ===================")
    print(f"  Training R² Score:    {train_r2:.4f}")
    print(f"  Testing R² Score:     {test_r2:.4f}")
    print(f"  Mean Absolute Error: {mae:.4f}")
    print(f"  Root Mean Sq Error:  {rmse:.4f}")
    print("========================================================\n")

    # 8. Export Model
    out_path = Path(output_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_pipeline, out_path)
    print(f"--> Saved trained model artifact to: {out_path.resolve()}\n")

if __name__ == "__main__":
    import sys
    data_file = sys.argv[1] if len(sys.argv) > 1 else "Student_Social_Media_And_Mental_Health_Impact.csv"
    train_and_export_model(data_file, "Mental_Health_Model.pkl")
