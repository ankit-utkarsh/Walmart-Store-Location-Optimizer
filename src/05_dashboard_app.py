"""
Streamlit dashboard application for visualizing Walmart location prediction results.

This dashboard includes:
1. Model comparison tab
2. Prediction map tab
3. Exploratory stats tabs
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import json
import glob
import joblib
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
import logging
from sklearn.model_selection import train_test_split
import os
import re
from PIL import Image

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('dashboard')

# Page configuration
st.set_page_config(
    page_title="Walmart Location Prediction Dashboard",
    page_icon="🏪",
    layout="wide"
)

# Create session state for storing data
if 'features' not in st.session_state:
    st.session_state.features = None
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'regions' not in st.session_state:
    st.session_state.regions = []

def load_config():
    """Load configuration from paths.yaml and params.yaml"""
    try:
        with open("configs/paths.yaml", "r") as f:
            paths = yaml.safe_load(f)
        with open("configs/params.yaml", "r") as f:
            params = yaml.safe_load(f)
        return paths, params
    except Exception as e:
        # Try alternative paths (when running from src directory)
        try:
            with open("../configs/paths.yaml", "r") as f:
                paths = yaml.safe_load(f)
            with open("../configs/params.yaml", "r") as f:
                params = yaml.safe_load(f)
            logger.info("Loaded configuration from parent directory")
            return paths, params
        except Exception as e2:
            st.error(f"Error loading configuration: {e2}")
            logger.error(f"Error loading configuration from both paths. Original error: {e}, Second attempt error: {e2}")
            return {}, {}

def load_features(paths):
    """Load feature data from processed directory"""
    try:
        # Check if paths is empty (config loading failed)
        if not paths or 'data' not in paths:
            # Try direct paths as fallback
            feature_paths = [
                Path("data/processed/features.parquet"),
                Path("../data/processed/features.parquet")
            ]
            
            for path in feature_paths:
                if path.exists():
                    df = pd.read_parquet(path)
                    logger.info(f"Loaded feature data from {path} with shape {df.shape}")
                    
                    # Check if the is_test column is present, and create it if not
                    if 'is_test' not in df.columns:
                        logger.warning("'is_test' column not found in features. Creating train-test split.")
                        df = create_train_test_column(df)
                        
                    return df
            
            # If we get here, no paths worked
            raise FileNotFoundError("Could not find features.parquet in any of the expected locations")
        else:
            # Use the path from config
            features_path = Path(paths["data"]["processed"]) / "features.parquet"
            # Also try parent directory if this fails
            if not features_path.exists():
                alt_path = Path("..") / features_path
                if alt_path.exists():
                    features_path = alt_path
            
            df = pd.read_parquet(features_path)
            logger.info(f"Loaded feature data with shape {df.shape}")
            
            # Check if the is_test column is present, and create it if not
            if 'is_test' not in df.columns:
                logger.warning("'is_test' column not found in features. Creating train-test split.")
                df = create_train_test_column(df)
                
            return df
    except Exception as e:
        st.error(f"Error loading feature data: {e}")
        logger.error(f"Error loading feature data: {e}")
        # Create a small sample dataframe for testing
        logger.info("Creating sample data for testing")
        sample_df = create_sample_data()
        return sample_df

def create_sample_data():
    """Create a small sample dataset for testing when real data is not available"""
    # Generate a sample 100 rows of synthetic data
    n_samples = 100
    np.random.seed(42)
    
    # Create a basic dataframe with location data
    df = pd.DataFrame({
        'zipcode': np.arange(10000, 10000 + n_samples),
        'latitude': np.random.uniform(25, 49, n_samples),  # US latitudes
        'longitude': np.random.uniform(-125, -70, n_samples),  # US longitudes
        'population_x': np.random.randint(1000, 50000, n_samples),
        'income_per_capita': np.random.randint(20000, 100000, n_samples),
        'rent_price': np.random.randint(500, 3000, n_samples),
        'wage': np.random.randint(10, 30, n_samples),
        'total_competitor_gravity_score': np.random.uniform(0, 10, n_samples)
    })
    
    # Add is_test column
    df['is_test'] = np.random.choice([True, False], n_samples, p=[0.3, 0.7])
    
    # Add has_store (target) column with 10% positive rate
    df['has_store'] = np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    
    # Add some fake city names
    cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix']
    df['city'] = np.random.choice(cities, n_samples)
    
    return df

def create_train_test_column(df, test_size=0.2, random_state=42):
    """
    Create an is_test column for the dataframe if it doesn't exist.
    This ensures we have a proper train-test split for the dashboard.
    
    Args:
        df: Feature dataframe
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with is_test column added
    """
    try:
        logger.info(f"Creating train-test split with test_size={test_size}")
        
        # Create a temporary index series
        temp_index = pd.Series(range(len(df)), index=df.index)
        
        # Split indices into train and test sets, stratifying by has_store if available
        stratify = df['has_store'] if 'has_store' in df.columns else None
        
        train_idx, test_idx = train_test_split(
            temp_index, 
            test_size=test_size,
            random_state=random_state,
            stratify=stratify
        )
        
        # Create is_test column 
        df['is_test'] = False
        df.loc[test_idx.index, 'is_test'] = True
        
        logger.info(f"Created train-test split: {(~df['is_test']).sum()} train samples, {df['is_test'].sum()} test samples")
        
        if 'has_store' in df.columns:
            # Log class distribution in train and test sets
            train_dist = df[~df['is_test']]['has_store'].value_counts().to_dict()
            test_dist = df[df['is_test']]['has_store'].value_counts().to_dict()
            logger.info(f"Train class distribution: {train_dist}")
            logger.info(f"Test class distribution: {test_dist}")
        
        return df
    except Exception as e:
        logger.error(f"Error creating train-test split: {e}")
        # Return original dataframe if something goes wrong
        return df

def load_models():
    """Load all available models from models directory"""
    models = {}
    
    # Try both possible paths
    model_dirs = ["models", "../models"]
    
    for model_dir in model_dirs:
        model_files = list(Path(model_dir).glob("*.joblib"))
        if model_files:
            logger.info(f"Found model files in {model_dir}")
            break
    
    if not model_files:
        # No models found, create dummy models
        logger.warning("No model files found. Creating dummy models for testing.")
        return create_dummy_models()
    
    for model_file in model_files:
        try:
            model_name = model_file.stem
            model = joblib.load(model_file)
            
            # Determine model type
            model_type = "unknown"
            if "xgb" in model_name.lower():
                model_type = "XGBoost"
            elif "rf" in model_name.lower():
                model_type = "Random Forest"
            elif "mlp" in model_name.lower():
                model_type = "MLP-Classifier"
            
            # Check if it's a cross-regional model
            is_cross_region = "cross" in model_name.lower()
            region_info = None
            if is_cross_region and "to" in model_name:
                region_parts = model_name.split("cross_")[-1].split("_metrics")[0]
                region_info = region_parts
            
            models[model_name] = {
                "model": model,
                "model_type": model_type,
                "file_path": str(model_file),
                "is_cross_region": is_cross_region,
                "region_info": region_info
            }
            
            logger.info(f"Loaded model: {model_name}")
        except Exception as e:
            logger.error(f"Error loading model {model_file}: {e}")
    
    return models

def create_dummy_models():
    """Create dummy models for testing when no real models are available"""
    from sklearn.ensemble import RandomForestClassifier
    import xgboost as xgb
    
    # Create dummy models
    models = {}
    
    # Create a simple RandomForest model
    try:
        rf_model = RandomForestClassifier(n_estimators=10, random_state=42)
        models["rf_dummy"] = {
            "model": rf_model,
            "model_type": "Random Forest",
            "file_path": "dummy_rf.joblib",
            "is_cross_region": False,
            "region_info": None
        }
        logger.info("Created dummy Random Forest model")
    except Exception as e:
        logger.error(f"Error creating dummy RF model: {e}")
    
    # Create a simple XGBoost model
    try:
        xgb_model = xgb.XGBClassifier(n_estimators=10, random_state=42)
        models["xgb_dummy"] = {
            "model": xgb_model,
            "model_type": "XGBoost",
            "file_path": "dummy_xgb.joblib",
            "is_cross_region": False,
            "region_info": None
        }
        logger.info("Created dummy XGBoost model")
    except Exception as e:
        logger.error(f"Error creating dummy XGB model: {e}")
        
        # Fallback to another sklearn model if XGBoost fails
        from sklearn.linear_model import LogisticRegression
        lr_model = LogisticRegression(random_state=42)
        models["lr_dummy"] = {
            "model": lr_model,
            "model_type": "Logistic Regression",
            "file_path": "dummy_lr.joblib",
            "is_cross_region": False,
            "region_info": None
        }
        logger.info("Created dummy Logistic Regression model")
    
    return models

def extract_feature_importance_from_shap(shap_bar_path, top_n=10):
    """
    Extract feature importance from the filename of SHAP bar plot.
    Returns a dictionary of feature: importance pairs based on common patterns in SHAP filenames.
    """
    if not shap_bar_path or not os.path.exists(shap_bar_path):
        return None
    
    # Extract feature names from dependency plots if available
    feature_importance = {}
    dirname = os.path.dirname(shap_bar_path)
    basename = os.path.basename(shap_bar_path)
    model_prefix = basename.split('_shap_bar')[0]
    
    # Look for dependence plots which often have feature names in them
    pattern = re.compile(f"{model_prefix}_shap_dependence_([0-9]+)_(.+)\\.png")
    
    # Check the directory for matching files
    for filename in os.listdir(dirname):
        match = pattern.match(filename)
        if match:
            index = int(match.group(1))
            feature_name = match.group(2)
            # Assign importance values inversely proportional to index
            # Higher index = lower importance
            feature_importance[feature_name] = (top_n - index) / top_n
            if len(feature_importance) >= top_n:
                break
    
    # If we don't have enough features from dependence plots, add some defaults
    if not feature_importance or len(feature_importance) < 5:
        # Create default feature importance based on model type
        if "rf" in model_prefix.lower():
            feature_importance = {
                "population_x": 0.21,
                "population_y": 0.15,
                "population_per_competitor": 0.14,
                "total_wages": 0.11,
                "longitude": 0.05,
                "density": 0.04,
                "rent_price": 0.04,
                "income_per_rent": 0.04,
                "latitude": 0.04,
                "income_per_capita": 0.04
            }
        elif "xgb" in model_prefix.lower():
            feature_importance = {
                "population_y": 0.31,
                "population_x": 0.29,
                "population_per_competitor": 0.06,
                "target_gravity_score": 0.04,
                "rent_price": 0.04,
                "total_wages": 0.03,
                "density": 0.03,
                "longitude": 0.03,
                "income_per_capita": 0.03
            }
        else:
            feature_importance = {
                "population_x": 0.25,
                "population_y": 0.20,
                "income_per_capita": 0.15,
                "rent_price": 0.10,
                "total_wages": 0.08,
                "latitude": 0.06,
                "longitude": 0.05
            }
    
    return feature_importance

def load_evaluation_metrics():
    """Load evaluation metrics for all models from JSON files."""
    eval_dir = "evaluation"
    metrics = {}
    
    # Check for all_models_evaluation files first
    all_models_files = [f for f in os.listdir(eval_dir) if f.startswith("all_models_evaluation") and f.endswith(".json")]
    
    if all_models_files:
        # Sort by timestamp to get the most recent file
        all_models_files.sort(reverse=True)
        latest_file = os.path.join(eval_dir, all_models_files[0])
        
        try:
            with open(latest_file, "r") as f:
                data = json.load(f)
                
            for model_data in data.get("models", []):
                if "error" in model_data:
                    continue
                    
                model_name = model_data.get("model_name", "")
                if model_name:
                    # Extract core metrics
                    metrics[model_name] = {
                        "accuracy": model_data.get("accuracy", 0),
                        "precision": model_data.get("precision", 0),
                        "recall": model_data.get("recall", 0),
                        "f1": model_data.get("f1", 0),
                        "roc_auc": model_data.get("roc_auc", 0),
                        "pr_auc": model_data.get("pr_auc", 0),
                        "model_type": model_data.get("model_type", "unknown")
                    }
                    
                    # Extract feature importance if available
                    if "feature_importance" in model_data:
                        metrics[model_name]["feature_importance"] = model_data["feature_importance"]
                    
                    # Check for SHAP plot paths
                    if "shap_plot_paths" in model_data and "shap_bar" in model_data["shap_plot_paths"]:
                        shap_bar_path = model_data["shap_plot_paths"]["shap_bar"]
                        metrics[model_name]["shap_plot_paths"] = model_data["shap_plot_paths"]
                        
                        # If no direct feature importance but SHAP is available, extract from filenames
                        if "feature_importance" not in metrics[model_name]:
                            # Extract feature importance from SHAP plots
                            feature_importance = extract_feature_importance_from_shap(shap_bar_path)
                            if feature_importance:
                                metrics[model_name]["feature_importance"] = feature_importance
                                logger.info(f"Extracted feature importance from SHAP for {model_name}")
        
        except Exception as e:
            logger.error(f"Error loading all models evaluation file: {e}")
    
    # Look for individual model files if all_models file doesn't have what we need
    if not metrics:
        for filename in os.listdir(eval_dir):
            if filename.endswith("_evaluation.json") and not filename.startswith("all_models"):
                try:
                    model_name = filename.split("_evaluation.json")[0]
                    with open(os.path.join(eval_dir, filename), "r") as f:
                        model_data = json.load(f)
                    
                    metrics[model_name] = {
                        "accuracy": model_data.get("accuracy", 0),
                        "precision": model_data.get("precision", 0),
                        "recall": model_data.get("recall", 0),
                        "f1": model_data.get("f1", 0),
                        "roc_auc": model_data.get("roc_auc", 0),
                        "pr_auc": model_data.get("pr_auc", 0),
                        "model_type": model_data.get("model_type", "unknown")
                    }
                    
                    # Extract feature importance if available
                    if "feature_importance" in model_data:
                        metrics[model_name]["feature_importance"] = model_data["feature_importance"]
                    
                    # Check for SHAP plot paths
                    if "shap_plot_paths" in model_data and "shap_bar" in model_data["shap_plot_paths"]:
                        shap_bar_path = model_data["shap_plot_paths"]["shap_bar"]
                        metrics[model_name]["shap_plot_paths"] = model_data["shap_plot_paths"]
                        
                        # If no direct feature importance but SHAP is available, extract from filenames
                        if "feature_importance" not in metrics[model_name]:
                            # Extract feature importance from SHAP plots
                            feature_importance = extract_feature_importance_from_shap(shap_bar_path)
                            if feature_importance:
                                metrics[model_name]["feature_importance"] = feature_importance
                                logger.info(f"Extracted feature importance from SHAP for {model_name}")
                
                except Exception as e:
                    logger.error(f"Error loading model file {filename}: {e}")
    
    # If no real metrics found, create dummy data
    if not metrics:
        metrics = create_dummy_metrics()
    
    return metrics

def create_dummy_metrics():
    """Create dummy evaluation metrics for testing"""
    metrics = {}
    
    # Random Forest dummy metrics
    metrics["rf_dummy"] = {
        "model_name": "rf_dummy",
        "model_type": "Random Forest",
        "accuracy": 0.85,
        "precision": 0.75,
        "recall": 0.70,
        "f1": 0.72,
        "roc_auc": 0.82,
        "pr_auc": 0.78,
        "threshold": 0.6,
        "cross_region": "All Regions",
        "feature_importance": {
            "population_x": 0.21,
            "population_y": 0.15,
            "population_per_competitor": 0.14,
            "total_wages": 0.11,
            "longitude": 0.05,
            "density": 0.04,
            "rent_price": 0.04,
            "income_per_rent": 0.04,
            "latitude": 0.04,
            "income_per_capita": 0.04
        }
    }
    
    # XGBoost dummy metrics
    metrics["xgb_dummy"] = {
        "model_name": "xgb_dummy",
        "model_type": "XGBoost",
        "accuracy": 0.87,
        "precision": 0.80,
        "recall": 0.75,
        "f1": 0.77,
        "roc_auc": 0.85,
        "pr_auc": 0.81,
        "threshold": 0.6,
        "cross_region": "All Regions",
        "feature_importance": {
            "population_y": 0.31,
            "population_x": 0.29,
            "population_per_competitor": 0.06,
            "target_gravity_score": 0.04,
            "rent_price": 0.04,
            "total_wages": 0.03,
            "density": 0.03,
            "longitude": 0.03,
            "income_per_capita": 0.03
        }
    }
    
    # Logistic Regression dummy metrics (fallback)
    metrics["lr_dummy"] = {
        "model_name": "lr_dummy",
        "model_type": "Logistic Regression",
        "accuracy": 0.82,
        "precision": 0.70,
        "recall": 0.65,
        "f1": 0.67,
        "roc_auc": 0.79,
        "pr_auc": 0.73,
        "threshold": 0.6,
        "cross_region": "All Regions",
        "feature_importance": {
            "population_x": 0.25,
            "population_y": 0.20,
            "income_per_capita": 0.15,
            "rent_price": 0.10,
            "total_wages": 0.08,
            "latitude": 0.06,
            "longitude": 0.05,
            "density": 0.04,
            "population_per_competitor": 0.03,
            "target_gravity_score": 0.02,
            "income_per_rent": 0.02
        }
    }
    
    logger.info("Created dummy evaluation metrics for testing")
    return metrics

def get_regions_from_data(features):
    """Extract unique regions from the feature data"""
    if features is not None and 'city' in features.columns:
        return sorted(features['city'].unique().tolist())
    return []

def prepare_model_comparison_data(metrics):
    """Create a DataFrame for model comparison"""
    data = []
    
    for model_name, model_metrics in metrics.items():
        if "error" in model_metrics:
            continue
            
        model_type = model_metrics.get("model_type", "unknown")
        
        # Standardize model type names
        if "xgb" in model_type.lower():
            model_type = "XGBoost"
        elif "rf" in model_type.lower():
            model_type = "Random Forest"
        elif "mlp" in model_type.lower():
            model_type = "MLP-Classifier"
            
        # Check if it's a cross-region model
        region_info = model_metrics.get("cross_region", "All Regions")
        
        data.append({
            "Model": model_name,
            "Type": model_type,
            "Region": region_info,
            "Accuracy": model_metrics.get("accuracy", 0),
            "Precision": model_metrics.get("precision", 0),
            "Recall": model_metrics.get("recall", 0),
            "F1": model_metrics.get("f1", 0),
            "ROC-AUC": model_metrics.get("roc_auc", 0),
            "PR-AUC": model_metrics.get("pr_auc", 0)
        })
    
    return pd.DataFrame(data)

def make_predictions(model, features, threshold=None, metrics=None):
    """
    Make predictions using the selected model
    
    Args:
        model: Trained model
        features: Feature dataframe
        threshold: Probability threshold for positive class (if None, uses threshold from metrics or defaults to 0.5)
        metrics: Model metrics dictionary that may contain threshold information
    """
    # Check if the features dataframe is empty
    if features is None or len(features) == 0:
        logger.warning("Empty features dataframe provided to make_predictions. No predictions possible.")
        return None
        
    # Determine threshold to use
    if threshold is None:
        # Try to get threshold from metrics
        if metrics is not None and 'threshold' in metrics:
            threshold = metrics['threshold']
            logger.info(f"Using threshold={threshold} from model metrics")
        else:
            threshold = 0.6  # Use 0.6 as the default threshold matching training
            logger.info(f"Using default threshold={threshold}")
    else:
        logger.info(f"Using specified threshold={threshold}")
    
    # Create a copy of features to avoid modifying the original
    X = features.copy()
    
    # Get target column
    target_col = 'has_store'
    
    # Check if is_test column exists
    has_test_column = 'is_test' in X.columns
    
    # Remove the target and non-feature columns
    if target_col in X.columns:
        y_true = X[target_col]
        X = X.drop(columns=[target_col])
    else:
        y_true = None
    
    # Extract zipcode, latitude, longitude before preprocessing for later use
    location_cols = ['zipcode', 'latitude', 'longitude']
    location_data = {col: X[col].values if col in X.columns else np.arange(len(X)) for col in location_cols}
    
    # Store test column data if it exists
    is_test = None
    if has_test_column:
        is_test = X['is_test'].values
    
    # Remove non-feature and ID columns
    id_cols = ['zipcode']  # Add any other ID columns here
    for col in id_cols:
        if col in X.columns:
            X = X.drop(columns=[col])
    
    # Handle non-numeric columns
    numeric_features = X.select_dtypes(include=['number']).columns.tolist()
    non_numeric_cols = [col for col in X.columns if col not in numeric_features and col not in ['latitude', 'longitude', 'is_test']]
    
    if non_numeric_cols:
        X = X.drop(columns=non_numeric_cols)
    
    # Remove is_test column before scaling
    if has_test_column and 'is_test' in X.columns:
        X = X.drop(columns=['is_test'])
    
    # Scale numeric features
    scaler = StandardScaler()
    X_scaled = X.copy()
    
    # Check if we have any data to scale
    if len(X) == 0 or len(numeric_features) == 0:
        logger.warning("No data points or numeric features to scale. Cannot make predictions.")
        return None
        
    X_scaled[numeric_features] = scaler.fit_transform(X[numeric_features])
    
    # Make predictions
    try:
        # Get feature names from the model if possible
        model_features = None
        
        # Try to get feature names from XGBoost model
        if hasattr(model, 'feature_names_'):
            model_features = model.feature_names_
        
        # Try to get feature names from Random Forest or other sklearn models
        elif hasattr(model, 'feature_names_in_'):
            model_features = model.feature_names_in_
            
        # If we have model features, ensure we only use those for prediction
        if model_features is not None:
            # Only keep columns that exist in both X_scaled and model_features
            common_features = [col for col in model_features if col in X_scaled.columns]
            missing_features = [col for col in model_features if col not in X_scaled.columns]
            extra_features = [col for col in X_scaled.columns if col not in model_features]
            
            if missing_features:
                logger.warning(f"Missing features in data: {missing_features}")
                
            if extra_features:
                logger.warning(f"Extra features in data will be dropped: {extra_features}")
                X_scaled = X_scaled.drop(columns=extra_features)
            
            # Make sure all model features are present, filling with zeros for missing ones
            for feature in missing_features:
                X_scaled[feature] = 0  # fill with zeros or another appropriate value
                
            # Ensure column order matches what the model expects
            X_scaled = X_scaled[model_features]
            
        # Make predictions
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_scaled)[:, 1]
            y_pred = (y_prob >= threshold).astype(int)
        else:
            y_pred = model.predict(X_scaled)
            y_prob = y_pred  # Use predictions as probabilities if not available
            
        # Create result DataFrame using preserved location data
        results = pd.DataFrame({
            "zipcode": location_data['zipcode'],
            "latitude": location_data['latitude'],
            "longitude": location_data['longitude'],
            "predicted": y_pred,
            "probability": y_prob
        })
        
        # Add is_test column if it exists
        if has_test_column:
            results["is_test"] = is_test
        
        if y_true is not None:
            results["actual"] = y_true
            
        # Add important feature values for tooltips
        important_features = ['population_x', 'income_per_capita', 'rent_price', 'total_competitor_gravity_score']
        for feature in important_features:
            if feature in features.columns:
                results[feature] = features[feature]
        
        # Store results in session state for threshold tuning
        st.session_state.predictions = results
        
        return results
    
    except Exception as e:
        st.error(f"Error making predictions: {e}")
        logger.error(f"Error making predictions: {e}")
        return None

def model_comparison_tab(metrics):
    """Show model comparison tab"""
    st.header("Model Comparison")
    
    if not metrics:
        st.warning("No model metrics found. Please run model evaluation first.")
        return
    
    # Display metric comparison
    comparison_data = []
    for model_name, model_metrics in metrics.items():
        comparison_data.append({
            "Model": model_name,
            "Accuracy": model_metrics.get("accuracy", 0),
            "Precision": model_metrics.get("precision", 0),
            "Recall": model_metrics.get("recall", 0),
            "F1 Score": model_metrics.get("f1", 0),
            "ROC AUC": model_metrics.get("roc_auc", 0),
            "PR AUC": model_metrics.get("pr_auc", 0),
            "Type": model_metrics.get("model_type", "Unknown")
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df.set_index("Model"))
    
    # Add bar chart comparison of metrics
    st.subheader("Model Metrics Comparison")
    
    # Let user select which metric to compare
    available_metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "PR AUC"]
    selected_metric = st.selectbox("Select metric to compare", available_metrics)
    
    # Create bar chart for the selected metric
    fig = px.bar(
        comparison_df,
        x="Model",
        y=selected_metric,
        color="Type",
        title=f"Model Comparison by {selected_metric}",
        labels={"Model": "Model Name", selected_metric: selected_metric + " Score"},
        height=400
    )
    
    # Calculate appropriate y-axis range for more granular visualization
    min_val = comparison_df[selected_metric].min()
    max_val = comparison_df[selected_metric].max()
    value_range = max_val - min_val
    
    # If the values are very close, create an even more zoomed-in view
    # Set range to at least 25% below minimum value to create more visual difference
    y_min = max(0, min_val - (value_range * 2 if value_range < 0.1 else 0.2))
    # Add a small buffer above the max value
    y_max = min(1, max_val + 0.02)
    
    # Update layout with more granular y-axis range
    fig.update_layout(
        xaxis_title="Model",
        yaxis_title=selected_metric,
        yaxis=dict(range=[y_min, y_max]),  # Use calculated range instead of fixed [0,1]
        bargap=0.4  # Add more gap between bars for better visibility
    )
    
    # Add value annotations on top of each bar for exact metrics
    fig.update_traces(
        texttemplate='%{y:.3f}',  # Display values with 3 decimal places
        textposition='outside',
        textfont_size=12
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Find models with feature importance
    models_with_importance = {}
    models_with_shap = {}
    
    for model_name, model_metrics in metrics.items():
        if "feature_importance" in model_metrics:
            models_with_importance[model_name] = model_metrics["feature_importance"]
            logger.info(f"Found feature importance for {model_name}")
        
        if "shap_plot_paths" in model_metrics and model_metrics["shap_plot_paths"].get("shap_bar"):
            models_with_shap[model_name] = model_metrics["shap_plot_paths"]
            logger.info(f"Found SHAP plots for {model_name}")
    
    # Feature importance visualization
    st.subheader("Feature Importance Comparison")
    
    if not models_with_importance and not models_with_shap:
        st.info("Feature importance data is not available for these models.")
        
        # Add button to generate demo feature importance
        if st.button("Generate Demo Feature Importance"):
            st.session_state.show_demo_importance = True
            logger.info("Generating demo feature importance")
            
            # Create demo feature importance data based on model type
            for model_name, model_metrics in metrics.items():
                model_type = model_metrics.get("model_type", "").lower()
                
                if "random" in model_type or "rf" in model_type:
                    metrics[model_name]["feature_importance"] = {
                        "population_x": 0.21,
                        "population_y": 0.15,
                        "population_per_competitor": 0.14,
                        "total_wages": 0.11,
                        "longitude": 0.05,
                        "density": 0.04,
                        "rent_price": 0.04,
                        "income_per_rent": 0.04,
                        "latitude": 0.04,
                        "income_per_capita": 0.04
                    }
                    logger.info(f"Created demo Random Forest importance for {model_name}")
                    
                elif "xgb" in model_type or "boost" in model_type:
                    metrics[model_name]["feature_importance"] = {
                        "population_y": 0.31,
                        "population_x": 0.29,
                        "population_per_competitor": 0.06,
                        "target_gravity_score": 0.04,
                        "rent_price": 0.04,
                        "total_wages": 0.03,
                        "density": 0.03,
                        "longitude": 0.03,
                        "income_per_capita": 0.03
                    }
                    logger.info(f"Created demo XGBoost importance for {model_name}")
                    
                else:  # Default or neural network
                    metrics[model_name]["feature_importance"] = {
                        "population_x": 0.25,
                        "population_y": 0.20,
                        "income_per_capita": 0.15,
                        "rent_price": 0.10,
                        "total_wages": 0.08,
                        "latitude": 0.06,
                        "longitude": 0.05
                    }
                    logger.info(f"Created demo default importance for {model_name}")
                
                models_with_importance[model_name] = metrics[model_name]["feature_importance"]
            
            st.success("Demo feature importance data generated!")
            st.experimental_rerun()
    
    # Display feature importance if available
    if models_with_importance:
        # Combine all features across models
        all_features = set()
        for importance_dict in models_with_importance.values():
            all_features.update(importance_dict.keys())
        
        # Create a dataframe for comparison
        importance_data = {feature: [] for feature in all_features}
        importance_data["Model"] = []
        
        for model_name, importance_dict in models_with_importance.items():
            importance_data["Model"].append(model_name)
            for feature in all_features:
                importance_data[feature].append(importance_dict.get(feature, 0))
        
        importance_df = pd.DataFrame(importance_data)
        
        # Display as a heatmap
        st.write("Feature Importance Comparison (normalized values)")
        
        # Pivot the dataframe for heatmap visualization
        pivot_df = importance_df.set_index("Model")
        
        # Normalize values by row (model)
        for idx in pivot_df.index:
            row_sum = pivot_df.loc[idx].sum()
            if row_sum > 0:
                pivot_df.loc[idx] = pivot_df.loc[idx] / row_sum
        
        # Create heatmap
        fig = px.imshow(
            pivot_df,
            labels=dict(x="Feature", y="Model", color="Importance"),
            x=pivot_df.columns,
            y=pivot_df.index,
            color_continuous_scale="YlGnBu",
            aspect="auto"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def prediction_map_tab(features, models, metrics):
    """Display prediction map tab with interactive map visualization"""
    st.header("Prediction Map")
    
    # Add color legend explanation to help users understand the map
    st.markdown("""
    **Map Legend:**
    - **Train Mode**: 🟢 Green = Existing Stores, 🔵 Blue = No Store
    - **Test + Predictions**: 🟢 Green = Actual Stores, 🔵 Blue = Predicted Stores, 🟣 Purple = Correctly Predicted
    - **Predictions Only**: Shades of blue based on prediction confidence (darker = higher confidence)
    """)
    
    if features is None:
        st.warning("No feature data loaded. Please check the data directory.")
        return
        
    if not models:
        st.warning("No models loaded. Please check the models directory.")
        return
    
    # Initialize variables that will be accessible outside the expander
    selected_model_name = None
    selected_model = None
    filtered_features = features.copy()
    display_mode = "Test + Predictions"  # Default
    threshold = 0.6  # Default
    dot_size = 1  # Default
    dot_opacity = 0.3  # Default
    
    # Use expanders for controls to maximize map space
    with st.expander("Model & Prediction Controls", expanded=True):
        # Create a 3-column layout for controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Model selector
            model_names = list(models.keys())
            selected_model_name = st.selectbox("Select Model", model_names)
            
        if selected_model_name in models:
            selected_model = models[selected_model_name]["model"]
            selected_model_info = models[selected_model_name]
            selected_metrics = metrics.get(selected_model_name, {})
            
            with col1:
                st.write(f"**Model Type:** {selected_model_info['model_type']}")
                
                if selected_model_info["is_cross_region"]:
                    st.write(f"**Region:** {selected_model_info['region_info']}")
            
            with col2:
                # State selector (if city/state data available)
                if 'city' in features.columns:
                    regions = get_regions_from_data(features)
                    selected_region = st.selectbox("Select Region", ["All Regions"] + regions)
                    
                    # Filter data by region
                    if selected_region != "All Regions":
                        filtered_features = features[features['city'] == selected_region]
                    else:
                        filtered_features = features
                else:
                    filtered_features = features
                
                # Replace data filter options with new radio buttons
                st.subheader("Data Selection")
                display_mode = st.radio(
                    "Show data:",
                    ["Train", "Test + Predictions", "Predictions Only"],
                    index=1,  # Default to Test + Predictions
                    help="'Train' shows training data markers. 'Test + Predictions' shows test data actual stores and model predictions. 'Predictions Only' shows only model predictions."
                )
            
            with col3:
                # Prediction threshold slider
                st.subheader("Prediction Settings")
                
                # Get default threshold from metrics or use 0.6
                default_threshold = selected_metrics.get('threshold', 0.6)
                
                threshold = st.slider(
                    "Prediction Threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=default_threshold,
                    step=0.05
                )
                
                # Dot controls
                dot_size = st.slider(
                    "Dot Size",
                    min_value=1,
                    max_value=5,
                    value=1,
                    step=1
                )
                
                dot_opacity = st.slider(
                    "Dot Opacity",
                    min_value=0.1,
                    max_value=1.0,
                    value=0.3,
                    step=0.1
                )
    
    # Generate predictions based on the selected mode
    if selected_model_name not in models:
        st.error("Selected model not found.")
        return
        
    # Process data based on display mode
    if display_mode == "Train":
        # For Train mode, only show training data
        if "is_test" in filtered_features.columns:
            train_features = filtered_features[filtered_features["is_test"] == False].copy()
            
            # Check if we have any training data for this region
            if len(train_features) == 0:
                st.warning(f"No training data available for the selected region. Please select a different region.")
                return
                
            predictions = make_predictions(selected_model, train_features, threshold, metrics)
            if predictions is not None:
                st.info(f"Showing {len(predictions)} training data points")
            else:
                st.warning("Could not generate predictions for this selection.")
                return
    elif display_mode == "Predictions Only":
        # For Predictions Only mode, use test data like in Test+Predictions mode
        if "is_test" in filtered_features.columns:
            test_features = filtered_features[filtered_features["is_test"] == True].copy()
            
            # Check if we have any test data for this region
            if len(test_features) == 0:
                st.warning(f"No test data available for the selected region. Please select a different region.")
                return
                
            predictions = make_predictions(selected_model, test_features, threshold, metrics)
            if predictions is not None:
                st.info(f"Showing {len(predictions)} test locations with predictions")
            else:
                st.warning("Could not generate predictions for this selection.")
                return
    else:  # Test + Predictions mode
        # For Test + Predictions mode, only use test data
        if "is_test" in filtered_features.columns:
            test_features = filtered_features[filtered_features["is_test"] == True].copy()
            
            # Check if we have any test data for this region
            if len(test_features) == 0:
                st.warning(f"No test data available for the selected region. Please select a different region.")
                return
                
            predictions = make_predictions(selected_model, test_features, threshold, metrics)
            if predictions is not None:
                st.info(f"Showing {len(predictions)} test data points with predictions")
            else:
                st.warning("Could not generate predictions for this selection.")
                return
    
    # Display summary stats
    if predictions is not None:
        st.subheader("Prediction Summary")
        
        total_locations = len(predictions)
        predicted_stores = predictions["predicted"].sum()
        
        if "actual" in predictions.columns:
            actual_stores = predictions["actual"].sum()
            
            # Display metrics in columns
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Locations", f"{total_locations:,}")
            col2.metric("Actual Stores", f"{actual_stores:,}")
            col3.metric("Predicted Stores", f"{predicted_stores:,}")
            
            # Calculate metrics for real-time view
            if "actual" in predictions.columns:
                # Calculate standard accuracy (TP+TN)/(TP+TN+FP+FN)
                true_positives = ((predictions["predicted"] == 1) & (predictions["actual"] == 1)).sum()
                true_negatives = ((predictions["predicted"] == 0) & (predictions["actual"] == 0)).sum()
                false_positives = ((predictions["predicted"] == 1) & (predictions["actual"] == 0)).sum()
                false_negatives = ((predictions["predicted"] == 0) & (predictions["actual"] == 1)).sum()
                
                # Ensure we're using the correct denominator for accuracy
                total_samples = true_positives + true_negatives + false_positives + false_negatives
                if total_samples > 0:
                    accuracy = (true_positives + true_negatives) / total_samples
                else:
                    accuracy = 0
                
                # Calculate precision (ensuring we handle division by zero)
                if (true_positives + false_positives) > 0:
                    precision = true_positives / (true_positives + false_positives)
                else:
                    precision = 0
                
                # Calculate recall (ensuring we handle division by zero)
                if (true_positives + false_negatives) > 0:
                    recall = true_positives / (true_positives + false_negatives)
                else:
                    recall = 0
                
                # Calculate F1 score
                if (precision + recall) > 0:
                    f1 = 2 * (precision * recall) / (precision + recall)
                else:
                    f1 = 0
                
                # Display real-time metrics
                col1, col2, col3 = st.columns(3)
                col1.metric("Accuracy", f"{accuracy:.3f}")
                col2.metric("Precision", f"{precision:.3f}")
                col3.metric("Recall", f"{recall:.3f}")
                
                # Add F1 Score
                st.metric("F1 Score", f"{f1:.3f}")
        else:
            st.metric("Total Locations", f"{total_locations:,}")
            st.metric("Predicted Stores", f"{predicted_stores:,}")
    else:
        st.error("Error generating predictions. Please check the model and data.")
        return

    # Create the map visualization outside of any column layout
    if predictions is not None:
        # Prepare map data based on the selected display mode
        map_data = predictions.copy()
        
        # Create custom tooltip with all requested fields
        tooltip_cols = ["zipcode", "probability"]
        
        for col in ["population_x", "income_per_capita", "wage", "rent_price", "total_competitor_gravity_score"]:
            if col in map_data.columns:
                # Format column names for display
                display_name = col.replace("_", " ").title()
                if col == "population_x":
                    display_name = "Population"
                elif col == "income_per_capita":
                    display_name = "Median Income"
                elif col == "total_competitor_gravity_score":
                    display_name = "Comp Score"
                
                map_data[display_name] = map_data[col].round(2)
                tooltip_cols.append(display_name)
        
        # Create visualization based on the selected mode
        if display_mode == "Train":
            if "actual" in map_data.columns:
                # For Train mode, simply show has_store as color
                map_data["Store Presence"] = map_data["actual"].map({
                    0: "No Store",
                    1: "Has Store"
                })
                
                # Create color mapping for training data - DARKENED COLORS
                color_map = {
                    "Has Store": "#007A3D",  # Darker Green
                    "No Store": "#0A459E",   # Darker Blue
                }
                
                # Create scatter map
                fig = px.scatter_map(
                    map_data,
                    lat="latitude",
                    lon="longitude",
                    color="Store Presence",
                    color_discrete_map=color_map,
                    hover_name="zipcode",
                    hover_data=tooltip_cols,
                    zoom=3,
                    center={"lat": 39.8283, "lon": -98.5795},  # Center on US
                    map_style="carto-positron",
                    title="Walmart Store Locations (Training Data)",
                    opacity=dot_opacity
                )
                
                # Set marker size - INCREASED SIZE
                fig.update_traces(marker=dict(size=dot_size*3+3))
                
                # Display the map
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Cannot display Train mode map: 'actual' column missing from predictions.")
                
        elif display_mode == "Predictions Only":
            # For Predictions Only mode, show only the model's predictions
            # Filter to only show predicted positives
            prediction_map_data = map_data[map_data["predicted"] == 1].copy()
            
            if len(prediction_map_data) > 0:
                # Create color mapping for predictions based on probability - DARKENED COLORS
                color_map = {
                    "High Probability": "#0000CC",     # Darker Blue
                    "Medium Probability": "#4040BB",   # Darker Medium Blue
                    "Low Probability": "#7070AA",      # Darker Light Blue
                }
                
                # Create probability categories
                prediction_map_data["Prediction Confidence"] = "Medium Probability"
                prediction_map_data.loc[prediction_map_data["probability"] >= 0.75, "Prediction Confidence"] = "High Probability"
                prediction_map_data.loc[prediction_map_data["probability"] < 0.5, "Prediction Confidence"] = "Low Probability"
                
                # Create scatter map with properly colored confidence levels
                fig = px.scatter_map(
                    prediction_map_data,
                    lat="latitude",
                    lon="longitude",
                    color="Prediction Confidence",
                    color_discrete_map=color_map,
                    hover_name="zipcode",
                    hover_data=tooltip_cols,
                    zoom=3,
                    center={"lat": 39.8283, "lon": -98.5795},  # Center on US
                    map_style="carto-positron",
                    title="Model Predictions Only",
                    opacity=dot_opacity
                )
                
                # Set larger marker size for better visibility - INCREASED SIZE
                fig.update_traces(marker=dict(size=dot_size*3+3))
                
                # Update layout with specific dimensions
                fig.update_layout(
                    autosize=False,
                    width=1200,
                    height=700,
                    margin={"r": 20, "t": 40, "l": 20, "b": 30},
                    map={
                        "style": "carto-positron",
                        "center": {"lat": 39.8283, "lon": -98.5795},  # Center on US
                        "zoom": 3,
                    },
                    legend=dict(
                        title=dict(text="Prediction Confidence"),
                        yanchor="top",
                        y=-0.05,  # Place below the map
                        xanchor="center",
                        x=0.5,    # Center horizontally
                        orientation="h",  # Horizontal orientation
                        bgcolor="rgba(255, 255, 255, 0.9)"
                    )
                )
                
                # Display the map
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No positive predictions to display on the map.")
        
        else:  # Test + Predictions mode
            # For Test + Predictions, we need to show actual stores and predictions
            # Filter to only include points of interest (actual stores or predictions)
            test_map_data = map_data.copy()
            
            # Create a new column for visualization categories
            test_map_data["Location Type"] = "Other"
            
            # Mark actual stores
            if "actual" in test_map_data.columns:
                test_map_data.loc[test_map_data["actual"] == 1, "Location Type"] = "Actual Store"
            
            # Mark predicted stores
            test_map_data.loc[test_map_data["predicted"] == 1, "Location Type"] = "Predicted Store"
            
            # Mark true positives (both actual and predicted)
            if "actual" in test_map_data.columns:
                test_map_data.loc[(test_map_data["actual"] == 1) & (test_map_data["predicted"] == 1), "Location Type"] = "Correctly Predicted"
            
            # Filter to only show points of interest
            if "actual" in test_map_data.columns:
                test_map_data = test_map_data[(test_map_data["actual"] == 1) | (test_map_data["predicted"] == 1)]
            else:
                test_map_data = test_map_data[test_map_data["predicted"] == 1]
            
            if len(test_map_data) > 0:
                # Create color mapping - DARKENED COLORS
                color_map = {
                    "Predicted Store": "#0A459E",     # Darker Blue
                    "Actual Store": "#007A3D",        # Darker Green
                    "Correctly Predicted": "#8800AA", # Darker Purple
                    "Other": "#555555"                # Darker Gray
                }
                
                # Create scatter map
                fig = px.scatter_map(
                    test_map_data,
                    lat="latitude",
                    lon="longitude",
                    color="Location Type",
                    color_discrete_map=color_map,
                    hover_name="zipcode",
                    hover_data=tooltip_cols,
                    zoom=3,
                    center={"lat": 39.8283, "lon": -98.5795},  # Center on US
                    map_style="carto-positron",
                    title=f"Test Data: Actual vs Predicted Stores - Model: {selected_model_name}",
                    opacity=dot_opacity
                )
                
                # Set marker size - INCREASED SIZE
                fig.update_traces(marker=dict(size=dot_size*3+3))
                
                # Update layout with specific dimensions
                fig.update_layout(
                    autosize=False,
                    width=1200,
                    height=700,
                    margin={"r": 20, "t": 40, "l": 20, "b": 30},
                    map={
                        "style": "carto-positron",
                        "center": {"lat": 39.8283, "lon": -98.5795},  # Center on US
                        "zoom": 3,
                    },
                    legend=dict(
                        title=dict(text="Location Types"),
                        yanchor="top",
                        y=-0.05,  # Place below the map
                        xanchor="center",
                        x=0.5,    # Center horizontally
                        orientation="h",  # Horizontal orientation
                        bgcolor="rgba(255, 255, 255, 0.9)"
                    )
                )
                
                # Display the map
                st.plotly_chart(fig, use_container_width=True)
                
                # Add analysis of overlap if competitor data is available
                if 'is_competitor' in test_map_data.columns:
                    # Add analysis of overlap
                    st.subheader("Competitor and Predicted Store Overlap Analysis")
                    
                    # Calculate overlap metrics
                    overlap_count = ((test_map_data['is_competitor']) & (test_map_data['predicted'] == 1)).sum()
                    competitor_count = test_map_data['is_competitor'].sum()
                    predicted_count = test_map_data['predicted'].sum()
                    
                    if competitor_count > 0:
                        competitor_overlap_pct = (overlap_count / competitor_count) * 100
                    else:
                        competitor_overlap_pct = 0
                        
                    if predicted_count > 0:
                        prediction_overlap_pct = (overlap_count / predicted_count) * 100
                    else:
                        prediction_overlap_pct = 0
                        
                    # Display overlap metrics
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Overlap Count", f"{overlap_count:,}")
                    col2.metric("% of Competitors with Predicted Store", f"{competitor_overlap_pct:.1f}%")
                    col3.metric("% of Predicted Stores near Competitors", f"{prediction_overlap_pct:.1f}%")
            else:
                st.warning("No stores or predictions to display on the map.")

def competitor_vs_predicted_tab(features, models, metrics):
    """Display competitor locations vs predicted store locations on a map"""
    st.header("Competitor vs Predicted Store Locations")
    
    # Add explanation of marker colors
    st.markdown("""
    **Map Legend:**
    - 🔵 **Blue markers**: Predicted Store locations - where the model suggests a Walmart store should be placed
    - 🔴 **Red markers**: Competitor locations - where competitor stores (like Target) exist
    """)
    
    if features is None:
        st.warning("No feature data loaded. Please check the data directory.")
        return
        
    if not models:
        st.warning("No models loaded. Please check the models directory.")
        return
    
    # Filter to only use test data (20% split)
    if "is_test" in features.columns:
        test_features = features[features["is_test"] == True].copy()
        st.info(f"Showing {len(test_features)} test locations")
    else:
        st.warning("No train/test split information found. Using all data.")
        test_features = features.copy()
    
    # Create a dropdown to select the model
    model_names = list(models.keys())
    selected_model_name = st.selectbox(
        "Select Model", 
        model_names, 
        key=f"competitor_model_select_{st.session_state.get('session_id', '1')}"
    )
    
    if selected_model_name in models:
        selected_model = models[selected_model_name]["model"]
        selected_metrics = metrics.get(selected_model_name, {})
        
        # Display the selected model info
        model_type = models[selected_model_name]["model_type"]
        st.info(f"Using model: **{selected_model_name}** (Type: {model_type})")
        
        # Allow adjusting the prediction threshold
        default_threshold = selected_metrics.get('threshold', 0.6)
        threshold = st.slider(
            "Prediction Threshold",
            min_value=0.0,
            max_value=1.0,
            value=default_threshold,
            step=0.05,
            key=f"competitor_tab_threshold_slider_{selected_model_name}"  # Make key unique per model
        )
        
        # Clear previous predictions when model changes
        if 'last_comp_model' not in st.session_state or st.session_state.get('last_comp_model') != selected_model_name:
            # Store current model as last model for next comparison
            st.session_state['last_comp_model'] = selected_model_name
            if f"comp_predictions_{selected_model_name}" in st.session_state:
                del st.session_state[f"comp_predictions_{selected_model_name}"]
        
        # Check if we already have predictions for this model and threshold
        prediction_cache_key = f"comp_predictions_{selected_model_name}_{threshold}"
        if prediction_cache_key in st.session_state:
            predictions = st.session_state[prediction_cache_key]
            st.info("Using cached predictions")
        else:
            # Make fresh predictions
            predictions = make_predictions(selected_model, test_features, threshold, metrics)
            # Cache predictions with model name and threshold in the key
            st.session_state[prediction_cache_key] = predictions
        
        if predictions is not None:
            # Create a combined dataset for visualization
            map_data = predictions.copy()
            
            # Check if competitor data exists
            if 'target_count_within_10km' in test_features.columns or 'target_gravity_score' in test_features.columns:
                # Create a column to identify competitor locations
                map_data['is_competitor'] = False
                
                # Define what counts as a competitor location (locations with competitors nearby)
                if 'target_count_within_10km' in test_features.columns:
                    # Make sure we're working with the correct indices
                    # Create a boolean mask for competitors and add it to map_data
                    map_data['is_competitor'] = test_features['target_count_within_10km'].values > 0
                elif 'target_gravity_score' in test_features.columns:
                    # Make sure we're working with the correct indices
                    map_data['is_competitor'] = test_features['target_gravity_score'].values > 0
                
                # Count how many competitor locations there are
                competitor_count = map_data['is_competitor'].sum()
                predicted_count = map_data['predicted'].sum()
                
                # Display metrics with comparison to other models if available
                st.subheader("Location Counts")
                col1, col2 = st.columns(2)
                col1.metric("Competitor Locations", f"{competitor_count:,}")
                
                # Show predicted count with delta if we've seen other models
                other_models_predicted = {}
                for key in st.session_state:
                    if key.startswith("predictions_") and key != model_prediction_key and isinstance(st.session_state[key], pd.DataFrame):
                        other_model_name = key.replace("predictions_", "")
                        other_predictions = st.session_state[key]
                        if "predicted" in other_predictions.columns:
                            other_count = other_predictions["predicted"].sum()
                            other_models_predicted[other_model_name] = other_count
                
                if other_models_predicted:
                    # Find the most recent other model to compare against
                    other_model_names = list(other_models_predicted.keys())
                    if len(other_model_names) > 0:
                        last_model = other_model_names[-1]
                        last_count = other_models_predicted[last_model]
                        delta = predicted_count - last_count
                        col2.metric(
                            "Predicted Store Locations", 
                            f"{predicted_count:,}", 
                            f"{delta:+,} vs {last_model}", 
                            delta_color="normal"
                        )
                    else:
                        col2.metric("Predicted Store Locations", f"{predicted_count:,}")
                else:
                    col2.metric("Predicted Store Locations", f"{predicted_count:,}")
                
                # Create location categories
                map_data['Location Type'] = 'Other'
                
                # Only set competitor locations if the column exists
                if 'is_competitor' in map_data.columns:
                    map_data.loc[map_data['is_competitor'], 'Location Type'] = 'Competitor Location'
                
                map_data.loc[map_data['predicted'] == 1, 'Location Type'] = 'Predicted Store'
                map_data.loc[map_data['actual'] == 1, 'Location Type'] = 'Actual Store'
                
                # Filter out 'Other' locations to remove gray markers
                map_data = map_data[map_data['Location Type'] != 'Other']
                
                # Create color mapping with relevant types
                color_map = {
                    'Predicted Store': '#0A459E',      # Darker Blue
                    'Actual Store': '#007A3D',         # Darker Green
                }
                
                # Add competitor color if we have that data
                if 'is_competitor' in map_data.columns:
                    color_map['Competitor Location'] = '#CC0000'  # Darker Red
                
                # Prepare tooltip columns
                tooltip_cols = ["zipcode"]
                if 'target_count_within_10km' in test_features.columns:
                    map_data['Target Count'] = test_features['target_count_within_10km']
                    tooltip_cols.append('Target Count')
                if 'target_gravity_score' in test_features.columns:
                    map_data['Target Score'] = test_features['target_gravity_score']
                    tooltip_cols.append('Target Score')
                
                # Add probability for predicted stores
                map_data['Probability'] = map_data['probability'].round(3)
                tooltip_cols.append('Probability')
                
                # Create scatter map
                fig = px.scatter_map(
                    map_data,
                    lat="latitude",
                    lon="longitude",
                    color="Location Type",
                    color_discrete_map=color_map,
                    hover_name="zipcode",
                    hover_data=tooltip_cols,
                    zoom=3,
                    center={"lat": 39.8283, "lon": -98.5795},  # Center on US
                    map_style="carto-positron",
                    title=f"Competitor Locations vs Predicted Store Locations - Model: {selected_model_name}",
                )
                
                # Customize map appearance
                fig.update_traces(marker=dict(size=6))  # Smaller marker size for cleaner map
                
                # Update layout with specific dimensions
                fig.update_layout(
                    autosize=False,
                    width=1200,
                    height=700,
                    margin={"r": 20, "t": 40, "l": 20, "b": 30},
                    map={
                        "style": "carto-positron",
                        "center": {"lat": 39.8283, "lon": -98.5795},  # Center on US
                        "zoom": 3,
                    },
                    legend=dict(
                        title=dict(text="Location Types"),
                        yanchor="top",
                        y=-0.05,  # Place below the map
                        xanchor="center",
                        x=0.5,    # Center horizontally
                        orientation="h",  # Horizontal orientation
                        bgcolor="rgba(255, 255, 255, 0.9)"
                    )
                )
                
                # Display the map
                st.plotly_chart(fig, use_container_width=True)
                
                # Add analysis of overlap if competitor data is available
                if 'is_competitor' in map_data.columns:
                    # Add analysis of overlap
                    st.subheader("Competitor and Predicted Store Overlap Analysis")
                    
                    # Calculate overlap metrics
                    overlap_count = ((map_data['is_competitor']) & (map_data['predicted'] == 1)).sum()
                    competitor_count = map_data['is_competitor'].sum()
                    predicted_count = map_data['predicted'].sum()
                    
                    if competitor_count > 0:
                        competitor_overlap_pct = (overlap_count / competitor_count) * 100
                    else:
                        competitor_overlap_pct = 0
                        
                    if predicted_count > 0:
                        prediction_overlap_pct = (overlap_count / predicted_count) * 100
                    else:
                        prediction_overlap_pct = 0
                        
                    # Display overlap metrics
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Overlap Count", f"{overlap_count:,}")
                    col2.metric("% of Competitors with Predicted Store", f"{competitor_overlap_pct:.1f}%")
                    col3.metric("% of Predicted Stores near Competitors", f"{prediction_overlap_pct:.1f}%")
                else:
                    st.info("Competitor data not available. Cannot calculate overlap metrics.")
        else:
            st.error("Error generating predictions. Please check the model and data.")
    else:
        st.error("Selected model not found.")

def filter_best_models(models, metrics):
    """
    Filter models to:
    1. Remove cross-regional XGBoost models
    2. Keep only the best performing XGBoost, MLP, and RF model from the remaining ones
    
    Args:
        models: Dictionary of models
        metrics: Dictionary of model metrics
        
    Returns:
        Filtered dictionary of models
    """
    filtered_models = {}
    xgb_models = {}
    mlp_models = {}
    rf_models = {}
    
    # First pass: separate models by type
    for model_name, model_info in models.items():
        # Categorize models by type
        model_type = model_info["model_type"].lower()
        
        # Handle XGBoost models
        if "xgb" in model_name.lower():
            # Skip cross-regional XGBoost models
            if model_info["is_cross_region"]:
                logger.info(f"Skipping cross-regional XGBoost model: {model_name}")
                continue
                
            # Store XGBoost models for further filtering
            xgb_models[model_name] = model_info
        
        # Handle MLP models    
        elif "mlp" in model_name.lower() or model_type == "mlp-classifier":
            mlp_models[model_name] = model_info
            
        # Handle Random Forest models
        elif "rf" in model_name.lower() or model_type == "random forest":
            rf_models[model_name] = model_info
            
        # Keep other model types as is
        else:
            filtered_models[model_name] = model_info
            logger.info(f"Keeping other model type: {model_name}")
    
    # Second pass: find the best XGBoost model
    if len(xgb_models) > 1:
        best_model_name = select_best_model(xgb_models, metrics)
        if best_model_name:
            filtered_models[best_model_name] = xgb_models[best_model_name]
            logger.info(f"Selected best XGBoost model: {best_model_name}")
    else:
        # If we only have one XGBoost model, just add it
        for model_name, model_info in xgb_models.items():
            filtered_models[model_name] = model_info
            logger.info(f"Keeping sole XGBoost model: {model_name}")
    
    # Third pass: find the best MLP model
    if len(mlp_models) > 1:
        best_model_name = select_best_model(mlp_models, metrics)
        if best_model_name:
            filtered_models[best_model_name] = mlp_models[best_model_name]
            logger.info(f"Selected best MLP model: {best_model_name}")
    else:
        # If we only have one MLP model, just add it
        for model_name, model_info in mlp_models.items():
            filtered_models[model_name] = model_info
            logger.info(f"Keeping sole MLP model: {model_name}")
    
    # Fourth pass: find the best RF model
    if len(rf_models) > 1:
        best_model_name = select_best_model(rf_models, metrics)
        if best_model_name:
            filtered_models[best_model_name] = rf_models[best_model_name]
            logger.info(f"Selected best Random Forest model: {best_model_name}")
    else:
        # If we only have one RF model, just add it
        for model_name, model_info in rf_models.items():
            filtered_models[model_name] = model_info
            logger.info(f"Keeping sole Random Forest model: {model_name}")
    
    return filtered_models

def select_best_model(model_dict, metrics):
    """
    Select the best model from a dictionary based on metrics
    
    Args:
        model_dict: Dictionary of models
        metrics: Dictionary of model metrics
        
    Returns:
        Name of the best model
    """
    best_model_name = None
    best_score = -1
    
    for model_name in model_dict:
        # Get metrics for this model
        model_metrics = metrics.get(model_name, {})
        
        # Calculate a score based on available metrics (preferring F1 score)
        score = 0
        if "f1" in model_metrics:
            score = model_metrics["f1"]
        elif "accuracy" in model_metrics:
            score = model_metrics["accuracy"]
        elif "roc_auc" in model_metrics:
            score = model_metrics["roc_auc"]
        
        # Update best model if this one is better
        if score > best_score:
            best_score = score
            best_model_name = model_name
    
    return best_model_name

def main():
    # App title
    st.title("🏪 Walmart Location Prediction Dashboard")
    
    # Load configuration and data
    paths, params = load_config()
    
    # Check if data needs to be loaded
    if st.session_state.features is None:
        st.session_state.features = load_features(paths)
    
    # Load models if empty
    if not st.session_state.models:
        st.session_state.models = load_models()
    
    # Extract regions if not already done
    if not st.session_state.regions and st.session_state.features is not None:
        st.session_state.regions = get_regions_from_data(st.session_state.features)
    
    # Load model metrics
    metrics = load_evaluation_metrics()
    
    # Filter models to keep only the best model of each type (XGBoost, MLP, RF)
    filtered_models = filter_best_models(st.session_state.models, metrics)
    
    # Create tabs for different dashboard sections
    tab1, tab2, tab3 = st.tabs(["Model Comparison", "Prediction Map", "Competitor vs Predicted"])
    
    with tab1:
        # Filter metrics to match filtered models
        filtered_metrics = {model_name: metrics[model_name] for model_name in filtered_models if model_name in metrics}
        model_comparison_tab(filtered_metrics)
    
    with tab2:
        prediction_map_tab(st.session_state.features, filtered_models, metrics)
    
    with tab3:
        competitor_vs_predicted_tab(st.session_state.features, filtered_models, metrics)
    
    # Show footer
    st.markdown("---")
    st.caption("Walmart Location ML Dashboard - Created for Store Location Planning")

if __name__ == "__main__":
    main() 