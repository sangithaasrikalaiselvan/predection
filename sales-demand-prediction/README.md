# Sales Demand Prediction

This project aims to predict future sales demand using historical sales data. It supports both regression (predicting exact quantity) and classification (predicting demand buckets like High/Medium/Low).

## Project Structure

```
sales-demand-prediction/
├── data/
│   ├── raw/                  # Place your original CSV file here
│   ├── processed/            # Cleaned and feature-engineered data
│   └── README.md             # Data dictionary
├── notebooks/
│   └── 01_eda.ipynb          # Exploratory Data Analysis
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py # Data cleaning, encoding, scaling
│   ├── feature_engineering.py# Feature creation (date, lag, rolling)
│   ├── train_models.py       # Model training functions
│   ├── evaluate_models.py    # Model evaluation metrics
│   ├── visualize.py          # Plotting functions
│   └── predict.py            # Script for making predictions with a saved model
├── models/
│   └── (Saved model files, e.g., .pkl)
├── reports/
│   └── figures/              # Saved charts and plots
├── tests/
│   └── test_pipeline.py      # Unit tests
├── config.yaml               # Configuration for paths, models, and parameters
├── requirements.txt          # Python dependencies
├── main.py                   # Main script to run the full pipeline
└── README.md                 # This file
```

## How to Use

### 1. Setup

First, install the required Python packages:
```bash
pip install -r requirements.txt
```

### 2. Add Your Data

1.  Place your sales data CSV file inside the `data/raw/` directory.
2.  Open the `config.yaml` file.
3.  Update the `raw_path` to point to your CSV file (e.g., `data/raw/my_sales.csv`).
4.  Update the `target_column` to the name of the column you want to predict (e.g., `quantity_sold`).

### 3. Run the Pipeline

Execute the main script to run the entire pipeline from data preprocessing to model evaluation and saving:
```bash
python main.py
```

The script will:
- Load and preprocess your data.
- Engineer new features.
- Train Linear Regression, Decision Tree, and Random Forest models.
- Evaluate and compare the models.
- Save the best-performing model to the `models/` directory.
- Generate and save evaluation plots to the `reports/figures/` directory.

### 4. Interpret Outputs

- **Terminal Output**: You will see a comparison table of the models' performance metrics. The best model will be identified and saved.
- **`models/` directory**: Contains the saved `best_model.pkl` file.
- **`reports/figures/` directory**: Contains visualizations like the feature importance plot, actual vs. predicted plot, and others, which help in understanding the model's performance.

### 5. Make Predictions

You can use the `src/predict.py` script as a template to load the saved model and make predictions on new data.
