"""
Script to train machine learning models to predict optimal Walmart store locations.

This module loads the feature data created by 02_feature_build.py and trains one of 
several machine learning models (XGBoost, Random Forest, or MLP) to predict whether 
a ZIP code should have a Walmart store.

The module supports two training modes:
1. Standard train/test split (80% train, 20% test)
2. Cross-region experiment (train on one region/state, test on another)

Models and training metrics are saved for later evaluation and comparison.
"""
import pandas as pd
import numpy as np
import os
import sys
import json
import yaml
import joblib
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.under_sampling import RandomUnderSampler

# Import XGBoost if available
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('walmart_ml.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('train_model')

def load_config() -> Tuple[Dict, Dict]:
    """Load configuration from paths.yaml and params.yaml"""
    try:
        with open("configs/paths.yaml", "r") as f:
            paths = yaml.safe_load(f)
        with open("configs/params.yaml", "r") as f:
            params = yaml.safe_load(f)
        return paths, params
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        raise

def load_feature_data(paths: Dict) -> pd.DataFrame:
    """Load feature data from parquet file"""
    feature_path = Path(paths["data"]["processed"]) / "features.parquet"
    try:
        df = pd.read_parquet(feature_path)
        logger.info(f"Loaded feature data with shape {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Error loading feature data: {e}")
        raise

def preprocess_data(
    df: pd.DataFrame, 
    target_col: str = 'has_store',
    keep_cols: List[str] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Preprocess the data for model training
    
    Args:
        df: Feature dataframe
        target_col: Name of the target column
        keep_cols: List of columns to keep even if they're object type
        
    Returns:
        X: Feature dataframe
        y: Target series
    """
    logger.info("Preprocessing data for model training")
    
    # Make a copy to avoid modifying the original dataframe
    df = df.copy()
    
    # Check if target column exists
    if target_col not in df.columns:
        error_msg = f"Target column '{target_col}' not found in feature data"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    # Extract target variable
    y = df[target_col]
    
    # Remove target and non-feature columns from X
    non_feature_cols = ['zipcode', target_col]
    X = df.drop(columns=[col for col in non_feature_cols if col in df.columns])
    
    # Check for text columns that need encoding
    object_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    # Remove object columns except those in keep_cols
    if object_cols:
        cols_to_drop = [col for col in object_cols if keep_cols is None or col not in keep_cols]
        if cols_to_drop:
            logger.warning(f"Found object columns that need encoding: {cols_to_drop}")
            X = X.drop(columns=cols_to_drop)
    
    # Check for and handle missing values
    missing_cols = X.columns[X.isna().any()].tolist()
    if missing_cols:
        logger.warning(f"Found columns with missing values: {missing_cols}")
        # Fill missing values with median for numeric columns
        for col in missing_cols:
            if col in X.select_dtypes(include=np.number).columns:
                X[col] = X[col].fillna(X[col].median())
            else:
                # For object columns, fill with most common value
                X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else "UNKNOWN")
    
    logger.info(f"Preprocessed data: X shape {X.shape}, y shape {y.shape}")
    return X, y

def split_data(
    X: pd.DataFrame, 
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    downsample_ratio: float = 2.0,
    region_col: Optional[str] = None,
    train_regions: Optional[List[str]] = None,
    test_regions: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets, with optional downsampling and cross-region splitting
    
    Args:
        X: Feature dataframe
        y: Target series
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        downsample_ratio: Ratio of majority:minority class samples in training set and test set
        region_col: Column name to use for cross-region splitting
        train_regions: List of regions to use for training
        test_regions: List of regions to use for testing
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    # Handle cross-region splitting if specified
    if region_col and train_regions and test_regions:
        logger.info(f"Using cross-region split: train on {train_regions}, test on {test_regions}")
        
        # Verify region column exists in the dataframe
        if region_col not in X.columns:
            error_msg = f"Region column '{region_col}' not found in feature data"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Split based on regions
        train_mask = X[region_col].isin(train_regions)
        test_mask = X[region_col].isin(test_regions)
        
        X_train = X[train_mask].copy()
        y_train = y[train_mask].copy()
        X_test = X[test_mask].copy()
        y_test = y[test_mask].copy()
        
        logger.info(f"Cross-region split: {len(X_train)} train samples, {len(X_test)} test samples")
        logger.info(f"Train class distribution: {y_train.value_counts().to_dict()}")
        logger.info(f"Test class distribution: {y_test.value_counts().to_dict()}")
        
        # Remove region column from features after splitting
        if region_col in X_train.columns:
            X_train = X_train.drop(columns=[region_col])
        if region_col in X_test.columns:
            X_test = X_test.drop(columns=[region_col])
    else:
        # Standard train/test split with stratification
        logger.info(f"Using standard train/test split with test_size={test_size}")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Standard split: {len(X_train)} train samples, {len(X_test)} test samples")
        logger.info(f"Train class distribution: {y_train.value_counts().to_dict()}")
        logger.info(f"Test class distribution: {y_test.value_counts().to_dict()}")
    
    # Add is_test column to identify test data
    X_train['is_test'] = False
    X_test['is_test'] = True
    
    # Apply downsampling to the training set
    if downsample_ratio > 0:
        logger.info(f"Downsampling majority class in training set to a {downsample_ratio}:1 ratio")
        
        # Calculate sampling strategy for training set
        # (if downsample_ratio=2, we want 2 majority samples for each minority sample)
        minority_class = y_train.value_counts().idxmin()
        majority_class = y_train.value_counts().idxmax()
        
        minority_count = (y_train == minority_class).sum()
        target_majority_count = int(minority_count * downsample_ratio)
        
        sampling_strategy = {
            majority_class: target_majority_count,
            minority_class: minority_count
        }
        
        try:
            rus = RandomUnderSampler(
                sampling_strategy=sampling_strategy, 
                random_state=random_state
            )
            X_train_resampled, y_train_resampled = rus.fit_resample(X_train, y_train)
            
            logger.info(f"Downsampled train set from {len(X_train)} to {len(X_train_resampled)} samples")
            logger.info(f"New train class distribution: {pd.Series(y_train_resampled).value_counts().to_dict()}")
            
            X_train, y_train = X_train_resampled, y_train_resampled
        except Exception as e:
            logger.error(f"Error during downsampling training set: {e}. Using original train set.")
            
        # Apply the same downsampling to the test set
        logger.info(f"Downsampling majority class in test set to the same {downsample_ratio}:1 ratio")
        
        # Calculate sampling strategy for test set
        test_minority_class = y_test.value_counts().idxmin()
        test_majority_class = y_test.value_counts().idxmax()
        
        test_minority_count = (y_test == test_minority_class).sum()
        test_target_majority_count = int(test_minority_count * downsample_ratio)
        
        test_sampling_strategy = {
            test_majority_class: test_target_majority_count,
            test_minority_class: test_minority_count
        }
        
        try:
            test_rus = RandomUnderSampler(
                sampling_strategy=test_sampling_strategy, 
                random_state=random_state
            )
            X_test_resampled, y_test_resampled = test_rus.fit_resample(X_test, y_test)
            
            logger.info(f"Downsampled test set from {len(X_test)} to {len(X_test_resampled)} samples")
            logger.info(f"New test class distribution: {pd.Series(y_test_resampled).value_counts().to_dict()}")
            
            X_test, y_test = X_test_resampled, y_test_resampled
        except Exception as e:
            logger.error(f"Error during downsampling test set: {e}. Using original test set.")
    
    return X_train, X_test, y_train, y_test

def create_model(model_type: str, params: Dict) -> object:
    """
    Create a model based on the specified type and parameters
    
    Args:
        model_type: Type of model to create ('xgb', 'rf', or 'mlp')
        params: Dictionary of parameters from config
    
    Returns:
        Initialized model object
    """
    model_params = params.get("models", {}).get(model_type, {})
    
    if model_type == 'xgb':
        if not XGBOOST_AVAILABLE:
            error_msg = "XGBoost is not installed. Please install it with 'pip install xgboost'"
            logger.error(error_msg)
            raise ImportError(error_msg)
        
        logger.info("Creating XGBoost model")
        return xgb.XGBClassifier(
            n_estimators=model_params.get("n_estimators", 100),
            max_depth=model_params.get("max_depth", 6),
            learning_rate=model_params.get("learning_rate", 0.1),
            subsample=model_params.get("subsample", 0.8),
            colsample_bytree=model_params.get("colsample_bytree", 0.8),
            random_state=model_params.get("random_state", 42),
            n_jobs=-1
        )
    
    elif model_type == 'rf':
        logger.info("Creating Random Forest model")
        return RandomForestClassifier(
            n_estimators=model_params.get("n_estimators", 100),
            max_depth=model_params.get("max_depth", None),
            min_samples_split=model_params.get("min_samples_split", 2),
            min_samples_leaf=model_params.get("min_samples_leaf", 1),
            max_features=model_params.get("max_features", 'sqrt'),
            random_state=model_params.get("random_state", 42),
            n_jobs=-1
        )
    
    elif model_type == 'mlp':
        logger.info("Creating MLP model")
        
        # Get hidden layer sizes, default to [100, 50] for 2 hidden layers
        hidden_layer_sizes = model_params.get("hidden_layer_sizes", [100, 50])
        
        return MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=model_params.get("activation", 'relu'),
            solver=model_params.get("solver", 'adam'),
            alpha=model_params.get("alpha", 0.0001),
            batch_size=model_params.get("batch_size", 'auto'),
            learning_rate=model_params.get("learning_rate", 'adaptive'),
            max_iter=model_params.get("max_iter", 500),
            random_state=model_params.get("random_state", 42),
            early_stopping=model_params.get("early_stopping", True),
            validation_fraction=model_params.get("validation_fraction", 0.1)
        )
    
    else:
        error_msg = f"Unknown model type: {model_type}. Supported types are 'xgb', 'rf', and 'mlp'"
        logger.error(error_msg)
        raise ValueError(error_msg)

def train_model(
    model, 
    X_train: pd.DataFrame, 
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None
) -> object:
    """
    Train the model
    
    Args:
        model: Initialized model object
        X_train: Training features
        y_train: Training target
        X_val: Validation features (optional)
        y_val: Validation target (optional)
    
    Returns:
        Trained model
    """
    logger.info(f"Training {type(model).__name__} model on {len(X_train)} samples")
    
    try:
        # If validation data is provided and the model supports eval_set
        if X_val is not None and y_val is not None and hasattr(model, 'fit') and 'eval_set' in model.fit.__code__.co_varnames:
            logger.info("Using early stopping with validation data")
            model.fit(
                X_train, y_train, 
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=10,
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
        
        logger.info(f"Model {type(model).__name__} trained successfully")
        return model
    
    except Exception as e:
        logger.error(f"Error training model: {e}")
        raise

def evaluate_model(
    model, 
    X_test: pd.DataFrame, 
    y_test: pd.Series,
    threshold: float = 0.5
) -> Dict:
    """
    Evaluate the model and return metrics
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        threshold: Probability threshold for positive class prediction (default: 0.5)
    
    Returns:
        Dictionary of evaluation metrics
    """
    logger.info(f"Evaluating model on {len(X_test)} test samples with threshold={threshold}")
    
    try:
        # Get probability predictions if the model supports it
        y_pred_proba = None
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Apply custom threshold to probability predictions
            y_pred = (y_pred_proba >= threshold).astype(int)
            logger.info(f"Applied custom threshold of {threshold} to predictions")
        else:
            # If model doesn't support probability predictions, use standard predict
            y_pred = model.predict(X_test)
            logger.warning("Model doesn't support probability predictions. Using default predict method.")
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'threshold': threshold  # Include the threshold in the metrics
        }
        
        # Add AUC if probability predictions are available
        if y_pred_proba is not None:
            metrics['auc'] = roc_auc_score(y_test, y_pred_proba)
        
        # Add confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Log metrics
        logger.info(f"Evaluation metrics: accuracy={metrics['accuracy']:.4f}, precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, f1={metrics['f1']:.4f}")
        if 'auc' in metrics:
            logger.info(f"AUC: {metrics['auc']:.4f}")
        
        # Log classification report
        logger.info("\nClassification Report:\n" + classification_report(y_test, y_pred))
        
        return metrics
    
    except Exception as e:
        logger.error(f"Error evaluating model: {e}")
        raise

def save_model_and_metrics(
    model, 
    metrics: Dict, 
    model_type: str, 
    paths: Dict,
    feature_importance: Optional[Dict] = None,
    cross_region: Optional[str] = None
) -> str:
    """
    Save the trained model and evaluation metrics
    
    Args:
        model: Trained model
        metrics: Dictionary of evaluation metrics
        model_type: Type of model ('xgb', 'rf', or 'mlp')
        paths: Dictionary of paths from config
        feature_importance: Dictionary of feature importance scores (optional)
        cross_region: String identifying cross-region experiment, if applicable
    
    Returns:
        Path to the saved model
    """
    # Create timestamp for model files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create model directory if it doesn't exist
    model_dir = Path(paths.get("models", {}).get("output_dir", "models"))
    os.makedirs(model_dir, exist_ok=True)
    
    # Create filename with timestamp and optional cross-region info
    filename_base = f"{model_type}_{timestamp}"
    if cross_region:
        filename_base += f"_cross_{cross_region}"
    
    # Save model
    model_path = model_dir / f"{filename_base}.joblib"
    try:
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
    except Exception as e:
        logger.error(f"Error saving model: {e}")
        model_path = None
    
    # Save metrics
    metrics_path = model_dir / f"{filename_base}_metrics.json"
    try:
        # Convert numpy types to Python native types for JSON serialization
        serializable_metrics = {}
        for k, v in metrics.items():
            if isinstance(v, np.ndarray):
                serializable_metrics[k] = v.tolist()
            elif isinstance(v, np.integer):
                serializable_metrics[k] = int(v)
            elif isinstance(v, np.floating):
                serializable_metrics[k] = float(v)
            else:
                serializable_metrics[k] = v
        
        # Add feature importance to metrics if available
        if feature_importance:
            # Convert any numpy types in feature importance to Python native types
            serializable_importance = {}
            for feature, importance in feature_importance.items():
                if isinstance(importance, (np.integer, np.floating)):
                    serializable_importance[feature] = float(importance)
                else:
                    serializable_importance[feature] = importance
                    
            serializable_metrics['feature_importance'] = serializable_importance
            
        with open(metrics_path, 'w') as f:
            json.dump(serializable_metrics, f, indent=2)
        logger.info(f"Metrics saved to {metrics_path}")
    except Exception as e:
        logger.error(f"Error saving metrics: {e}")
    
    return str(model_path) if model_path else None

def extract_feature_importance(
    model, 
    X_train: pd.DataFrame
) -> Optional[Dict]:
    """
    Extract feature importance from the model if available
    
    Args:
        model: Trained model
        X_train: Training features
    
    Returns:
        Dictionary of feature importance scores, or None if not available
    """
    try:
        # Get feature importances based on model type
        feature_importance = None
        
        if hasattr(model, 'feature_importances_'):
            # For tree-based models (Random Forest, XGBoost)
            importances = model.feature_importances_
            feature_importance = dict(zip(X_train.columns, importances))
        elif hasattr(model, 'coef_'):
            # For linear models
            importances = np.abs(model.coef_[0])
            feature_importance = dict(zip(X_train.columns, importances))
        
        if feature_importance:
            # Sort by importance (descending)
            feature_importance = {k: v for k, v in sorted(
                feature_importance.items(), 
                key=lambda item: item[1], 
                reverse=True
            )}
            
            # Log top 10 features
            top_features = list(feature_importance.items())[:10]
            logger.info("Top 10 most important features:")
            for feature, importance in top_features:
                logger.info(f"  {feature}: {importance:.4f}")
        
        return feature_importance
    
    except Exception as e:
        logger.warning(f"Could not extract feature importance: {e}")
        return None

def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description='Train a machine learning model to predict optimal Walmart store locations.'
    )
    parser.add_argument(
        '--model_type',
        type=str,
        choices=['xgb', 'rf', 'mlp'],
        default='xgb',
        help='Type of model to train: xgb (XGBoost), rf (Random Forest), or mlp (Multi-layer Perceptron)'
    )
    parser.add_argument(
        '--cross_region',
        nargs='+',
        help='Specify regions for cross-region experiment. First region is training, second is testing.'
    )
    parser.add_argument(
        '--test_size',
        type=float,
        default=0.2,
        help='Proportion of data to use for testing (default: 0.2)'
    )
    parser.add_argument(
        '--random_state',
        type=int,
        default=42,
        help='Random state for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--downsample_ratio',
        type=float,
        default=2.0,
        help='Ratio of majority:minority class samples in both training and test sets (default: 2.0)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.5,
        help='Probability threshold for positive class prediction (default: 0.5)'
    )
    
    return parser.parse_args()

def main():
    """Main function to run the model training pipeline"""
    args = parse_args()
    
    logger.info(f"Starting model training process with model_type={args.model_type}")
    logger.info(f"Using probability threshold={args.threshold} for evaluation")
    if args.cross_region:
        logger.info(f"Cross-region experiment: {args.cross_region}")
    
    try:
        # Load configuration
        paths, params = load_config()
        logger.info("Configuration loaded successfully")
        
        # Load feature data
        df = load_feature_data(paths)
        
        # For cross-region experiments, keep the city column
        keep_cols = ['city'] if args.cross_region else None
        
        # Preprocess data
        X, y = preprocess_data(df, keep_cols=keep_cols)
        
        # Handle cross-region experiment if specified
        cross_region_str = None
        if args.cross_region:
            if len(args.cross_region) < 2:
                logger.error("Cross-region experiment requires at least two regions")
                sys.exit(1)
                
            # For cross-region, we need a city/region column
            region_col = 'city'  # Use city column since state_id was removed
            
            # Check if the region column exists
            if region_col not in X.columns:
                logger.error(f"Region column '{region_col}' not found in feature data")
                logger.info(f"Available columns: {X.columns.tolist()}")
                sys.exit(1)
                
            # Split regions into train and test
            train_regions = [city for city in df['city'].unique() if args.cross_region[0].lower() in city.lower()]
            test_regions = [city for city in df['city'].unique() if args.cross_region[1].lower() in city.lower()]
            
            if not train_regions:
                logger.error(f"No cities found containing '{args.cross_region[0]}'")
                sys.exit(1)
                
            if not test_regions:
                logger.error(f"No cities found containing '{args.cross_region[1]}'")
                sys.exit(1)
                
            logger.info(f"Found {len(train_regions)} cities for training and {len(test_regions)} cities for testing")
            logger.info(f"Training on cities containing '{args.cross_region[0]}', testing on cities containing '{args.cross_region[1]}'")
            
            cross_region_str = f"{args.cross_region[0]}_to_{args.cross_region[1]}"
            
            # Split data with cross-region approach
            X_train, X_test, y_train, y_test = split_data(
                X, y,
                test_size=args.test_size,
                random_state=args.random_state,
                downsample_ratio=args.downsample_ratio,
                region_col=region_col,
                train_regions=train_regions,
                test_regions=test_regions
            )
        else:
            # Standard train/test split
            X_train, X_test, y_train, y_test = split_data(
                X, y,
                test_size=args.test_size,
                random_state=args.random_state,
                downsample_ratio=args.downsample_ratio
            )
        
        # Scale features (only numerical features)
        num_cols = X_train.select_dtypes(include=np.number).columns
        
        if len(num_cols) > 0:
            scaler = StandardScaler()
            X_train_scaled_array = scaler.fit_transform(X_train[num_cols])
            X_test_scaled_array = scaler.transform(X_test[num_cols])
            
            # Create new DataFrames with scaled numeric values
            X_train_scaled = pd.DataFrame(X_train_scaled_array, columns=num_cols, index=X_train.index)
            X_test_scaled = pd.DataFrame(X_test_scaled_array, columns=num_cols, index=X_test.index)
            
            # Add back non-numeric columns
            for col in X_train.columns:
                if col not in num_cols:
                    X_train_scaled[col] = X_train[col]
                    X_test_scaled[col] = X_test[col]
        else:
            # If no numeric columns, just use the original data
            X_train_scaled = X_train.copy()
            X_test_scaled = X_test.copy()
        
        # Create and train model
        model = create_model(args.model_type, params)
        trained_model = train_model(model, X_train_scaled, y_train)
        
        # Evaluate model on test data with specified threshold
        metrics = evaluate_model(trained_model, X_test_scaled, y_test, threshold=args.threshold)
        
        # Evaluate model on training data with same threshold (for comparison)
        train_metrics = evaluate_model(trained_model, X_train_scaled, y_train, threshold=args.threshold)
        metrics['train_metrics'] = train_metrics
        
        # Extract feature importance
        feature_importance = extract_feature_importance(trained_model, X_train_scaled)
        
        # Save model and metrics
        save_model_and_metrics(
            trained_model, 
            metrics, 
            args.model_type, 
            paths,
            feature_importance=feature_importance,
            cross_region=cross_region_str
        )
        
        logger.info("Model training and evaluation completed successfully")
    
    except Exception as e:
        logger.error(f"Error in model training process: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main() 