# Walmart Location ML Project

This project uses machine learning to predict potential new Walmart store locations based on demographic, economic, and competitive data. The models analyze patterns in existing store placements to identify promising locations for future expansion.

## Project Overview

- **Purpose**: Predict optimal locations for new Walmart stores
- **Approach**: Analyze patterns in existing store locations using demographic and economic features
- **Models**: XGBoost, Random Forest, MLP Neural Networks
- **Output**: Interactive dashboard for visualizing and tuning predictions

## Recent Updates

- **Dashboard Improvements**: Fixed display of competitor locations (Target stores) on the prediction map
- **Conditional Rendering**: Enhanced dashboard robustness to handle missing data
- **Error Handling**: Improved error handling for various data configurations

## Project Structure

```
walmart‑location‑ml/
│
├── src/                         # Source code
│   ├── 01_load_raw.py           # Loads raw data from CSVs/GeoJSON → parquet
│   ├── 02_feature_build.py      # Builds features → features.parquet
│   ├── 03_train_model.py        # Trains ML models with type parameter
│   ├── 04_evaluate.py           # Evaluates models → metrics + visualizations
│   └── 05_dashboard_app.py      # Interactive Streamlit dashboard
│
├── configs/                     # Configuration files
│   ├── paths.yaml               # Data directories and file paths
│   └── params.yaml              # Model hyperparameters & processing settings
│
├── models/                      # Saved model artifacts (.joblib)
├── evaluation/                  # Model evaluation results (.json, .png)
│
├── data/
│   ├── raw/                     # Raw input data
│   │   ├── uszips.csv           # Zipcode demographic data
│   │   ├── wages_population.csv # Income and population data
│   │   ├── Walmart_Store_Locations.csv  # Walmart store coordinates
│   │   ├── target_store_locations.csv   # Target store locations (competitor)
│   │   └── ZORI_AllHomesPlusMultifamily_SSA.csv # Real estate pricing data
│   │
│   └── processed/               # Processed data files
│       ├── features.parquet     # Feature dataset for model training
│       └── ...                  # Other intermediate datasets
│
├── requirements.txt             # Project dependencies
└── README.md                    # This file
```

## Complete Setup Guide

### Environment Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd walmart-location-ml
```

2. Create a virtual environment:
```bash
# Using venv
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

If you don't have a requirements.txt file, install the core dependencies:
```bash
pip install pandas numpy scikit-learn xgboost shap streamlit plotly geopandas matplotlib seaborn joblib pyyaml
```

### Directory Setup

Ensure the required directories exist:
```bash
mkdir -p data/raw data/processed models evaluation
```

## Complete Pipeline Execution

Follow these steps to run the entire pipeline from scratch:

### 1. Data Preparation

First, place your raw data files in the `data/raw/` directory:
- `uszips.csv`: Demographic data by zipcode 
- `wages_population.csv`: Income and population data
- `Walmart_Store_Locations.csv`: Existing Walmart store locations
- `target_store_locations.csv`: Target store locations (competitor)
- `ZORI_AllHomesPlusMultifamily_SSA.csv`: Real estate pricing data

The exact format of these files is important. Check logs for specific errors if there are issues loading data.

### 2. Data Processing Pipeline

```bash
# Step 1: Load and convert raw data to parquet format
python src/01_load_raw.py

# Step 2: Build features dataset
python src/02_feature_build.py
```

### 3. Model Training

Train different model types:
```bash
# Train XGBoost model (recommended primary model)
python src/03_train_model.py --model_type xgb

# Train Random Forest model (optional alternative)
python src/03_train_model.py --model_type rf

# Train MLP Neural Network (optional alternative)
python src/03_train_model.py --model_type mlp
```

For cross-regional model training (optional):
```bash
# Train a model on one region and test on another
python src/03_train_model.py --model_type xgb --cross_region --source Chicago --target "Los Angeles"
```

### 4. Model Evaluation

Evaluate the trained models:
```bash
# Evaluate all trained models
python src/04_evaluate_model.py

# Evaluate a specific model
python src/04_evaluate_model.py --model_path models/xgb_20250420_203356.joblib
```

### 5. Dashboard Visualization

Launch the interactive dashboard:
```bash
# Start from the project root directory
streamlit run src/05_dashboard_app.py
```

**Important:** Always use the `streamlit run` command rather than directly running the Python file. This ensures the Streamlit context is properly set up.

The dashboard has three main tabs:
- **Model Comparison**: Compare performance metrics across models
- **Prediction Map**: Visualize predicted store locations on a map
- **Competitor vs Predicted**: See both competitor locations (red dots) and predicted Walmart store locations (blue dots)

## Dashboard Tips

- **Performance**: The dashboard may take a moment to load when processing large datasets
- **Filter Settings**: Use region filters to focus on specific geographic areas
- **Threshold Adjustment**: Experiment with different probability thresholds to optimize predictions
- **Map Interaction**: Zoom and pan the map to explore specific areas
- **Competitor Analysis**: The "Competitor vs Predicted" tab shows Target stores in red and potential Walmart locations in blue

## Configuration Details

### Data Paths (paths.yaml)

The `configs/paths.yaml` file specifies where data is stored:

```yaml
data:
  raw: data/raw
  processed: data/processed
  
models: models/
evaluation: evaluation/
```

### Model Parameters (params.yaml)

The `configs/params.yaml` file contains model hyperparameters and data processing settings:

```yaml
# Data processing
train_test_split:
  test_size: 0.2
  random_state: 42

# Feature engineering
feature_engineering:
  distance_radius_km: 10
  population_weight: 1.0
  income_weight: 0.8

# Model hyperparameters
models:
  xgboost:
    n_estimators: 200
    max_depth: 6
    learning_rate: 0.1
    objective: 'binary:logistic'
    
  random_forest:
    n_estimators: 200
    max_depth: 10
    
  mlp:
    hidden_layer_sizes: [100, 50]
    activation: 'relu'
    max_iter: 1000
```

## Dashboard Features

The interactive dashboard (`src/05_dashboard_app.py`) provides:

1. **Model Comparison Tab**
   - Performance metrics for all trained models
   - Bar charts comparing accuracy, precision, recall, etc.
   - Feature importance visualization

2. **Prediction Map Tab**
   - Interactive map visualization of predictions
   - Ability to select different models
   - Threshold adjustment for prediction tuning
   - Visualization of actual stores vs. model predictions

3. **Competitor vs Predicted Tab**
   - Map showing competitor locations (Target stores) in red
   - Predicted optimal Walmart store locations in blue
   - Analysis of overlap between competitors and predictions
   - Insights into market saturation and opportunity areas

## Troubleshooting

- **Missing data files**: Ensure all raw data files are in the `data/raw/` directory
- **Model loading issues**: Check that models have been trained and saved to the `models/` directory
- **Dashboard errors**: Verify that all pipeline steps have been completed in order
- **KeyError issues**: The dashboard has been updated to handle missing columns gracefully
- **Streamlit context errors**: Always use `streamlit run` to start the dashboard

## Advanced Usage

### Custom Model Training

Modify hyperparameters in `configs/params.yaml` before training to experiment with different settings.

### Cross-Regional Analysis

Train models on data from one region and test on another:
```bash
python src/03_train_model.py --model_type xgb --cross_region --source "New York" --target "Chicago"
```

### Feature Engineering

To add new features, modify the `src/02_feature_build.py` script and run it again to regenerate the features dataset 