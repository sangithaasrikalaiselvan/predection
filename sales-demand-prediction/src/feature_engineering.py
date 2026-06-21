# src/feature_engineering.py

import pandas as pd

def create_date_features(df):
    """Create features from the date column."""
    if 'date' in df.columns:
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['dayofweek'] = df['date'].dt.dayofweek
        df['quarter'] = df['date'].dt.quarter
    return df

def create_lag_features(df, target_column, lags):
    """Create lag features for the target variable."""
    for lag in lags:
        df[f'lag_{target_column}_{lag}'] = df[target_column].shift(lag)
    return df

def create_rolling_features(df, target_column, window):
    """Create rolling average features for the target variable."""
    df[f'rolling_mean_{target_column}_{window}'] = df[target_column].shift(1).rolling(window=window).mean()
    df[f'rolling_std_{target_column}_{window}'] = df[target_column].shift(1).rolling(window=window).std()
    return df
