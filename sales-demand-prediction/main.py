# main.py

import yaml
import pandas as pd
from src.data_preprocessing import (
    load_data,
    clean_data,
    encode_categorical_features,
    scale_numerical_features,
    split_data
)
from src.feature_engineering import (
    create_date_features,
    create_lag_features,
    create_rolling_features
)
from src.train_models import (
    train_linear_regression,
    train_decision_tree,
    train_random_forest,
    save_model
)
from src.evaluate_models import (
    get_regression_metrics,
    get_classification_metrics,
    compare_models
)
from src.visualize import (
    actual_vs_predicted_plot,
    feature_importance_plot,
    residual_plot,
    confusion_matrix_plot,
    roc_curve_plot
)

def main():
    """Main function to run the full ML pipeline."""
    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # 1. Load Data
    print("Loading data...")
    df = load_data(config['data']['raw_path'])

    # 2. Data Preprocessing
    print("Preprocessing data...")
    df = clean_data(df)
    
    # 3. Feature Engineering
    print("Engineering features...")
    df = create_date_features(df)
    # Lag and rolling features might need to be done after splitting to avoid data leakage
    # For simplicity in this template, we do it before.
    df = create_lag_features(df, config['training']['target_column'], config['features']['lags'])
    df = create_rolling_features(df, config['training']['target_column'], config['features']['rolling_window'])
    df.dropna(inplace=True) # Drop rows with NaNs created by lag/rolling features

    df = encode_categorical_features(df)
    # Target column might be dropped if it's not numerical after encoding
    # Ensure it's preserved or re-added if needed.
    
    # 4. Split Data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(
        df,
        config['training']['target_column'],
        config['training']['test_size'],
        config['training']['random_state']
    )
    
    # Scale numerical features after splitting
    X_train = scale_numerical_features(X_train)
    X_test = scale_numerical_features(X_test)

    # 5. Train Models
    print("Training models...")
    models = {
        'Linear Regression': train_linear_regression(X_train, y_train),
        'Decision Tree': train_decision_tree(
            X_train, y_train, 
            config['training']['task_type'], 
            config.get('decision_tree')
        ),
        'Random Forest': train_random_forest(
            X_train, y_train, 
            config['training']['task_type'], 
            config.get('random_forest')
        )
    }

    # 6. Evaluate Models
    print("Evaluating models...")
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        if config['training']['task_type'] == 'regression':
            metrics = get_regression_metrics(y_test, y_pred)
            results[name] = metrics
        else: # classification
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            metrics = get_classification_metrics(y_test, y_pred, y_prob)
            results[name] = metrics

    # 7. Compare and Save Best Model
    metrics_df = compare_models(results)
    if config['training']['task_type'] == 'regression':
        best_model_name = metrics_df['R2'].idxmax()
    else: # classification
        best_model_name = metrics_df['F1-Score'].idxmax()
        
    best_model = models[best_model_name]
    print(f"Best model: {best_model_name}")
    
    save_model(
        best_model, 
        config['models']['save_path'], 
        config['models']['best_model_filename']
    )
    print(f"Best model saved to {config['models']['save_path']}{config['models']['best_model_filename']}")

    # 8. Visualize Results
    print("Generating visualizations...")
    y_pred_best = best_model.predict(X_test)
    
    if config['training']['task_type'] == 'regression':
        actual_vs_predicted_plot(y_test, y_pred_best, f"{config['reports']['figures_path']}actual_vs_predicted.png")
        residual_plot(y_test, y_pred_best, f"{config['reports']['figures_path']}residual_plot.png")
    else: # classification
        classes = sorted(y_test.unique())
        confusion_matrix_plot(y_test, y_pred_best, classes, f"{config['reports']['figures_path']}confusion_matrix.png")
        if hasattr(best_model, 'predict_proba'):
            y_prob_best = best_model.predict_proba(X_test)[:, 1]
            roc_curve_plot(y_test, y_prob_best, f"{config['reports']['figures_path']}roc_curve.png")

    if hasattr(best_model, 'feature_importances_'):
        feature_importance_plot(best_model, X_train.columns, f"{config['reports']['figures_path']}feature_importance.png")

if __name__ == '__main__':
    main()
