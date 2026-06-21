# src/data_preprocessing.py

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

def load_data(path):
    """Load dataset from a CSV file."""
    return pd.read_csv(path)

def clean_data(df):
    """Handle missing values and correct data types."""
    # Example: Fill missing numerical values with the mean
    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        df[col].fillna(df[col].mean(), inplace=True)
    
    # Example: Convert date column to datetime
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        
    return df

def encode_categorical_features(df):
    """Encode categorical features using one-hot encoding."""
    categorical_cols = df.select_dtypes(include=['object']).columns
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    encoded_cols = pd.DataFrame(encoder.fit_transform(df[categorical_cols]))
    encoded_cols.columns = encoder.get_feature_names_out(categorical_cols)
    
    df = df.drop(columns=categorical_cols)
    df = pd.concat([df, encoded_cols], axis=1)
    
    return df

def scale_numerical_features(df):
    """Scale numerical features."""
    numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    return df

def split_data(df, target_column, test_size=0.2, random_state=42):
    """Split data into training and testing sets."""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
