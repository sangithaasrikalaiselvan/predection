# src/train_models.py

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import joblib
import os

def train_linear_regression(X_train, y_train):
    """Train a Linear Regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_decision_tree(X_train, y_train, task_type='regression', params=None):
    """Train a Decision Tree model for regression or classification."""
    if params is None:
        params = {}
    if task_type == 'regression':
        model = DecisionTreeRegressor(**params)
    else:
        model = DecisionTreeClassifier(**params)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, task_type='regression', params=None):
    """Train a Random Forest model for regression or classification."""
    if params is None:
        params = {}
    if task_type == 'regression':
        model = RandomForestRegressor(**params)
    else:
        model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    return model

def save_model(model, path, filename):
    """Save a trained model to a file."""
    if not os.path.exists(path):
        os.makedirs(path)
    joblib.dump(model, os.path.join(path, filename))
