"""
Script to evaluate trained Walmart location prediction models and generate visualizations.

This module loads trained models from the models/ directory and evaluates them on test data.
It generates performance metrics, SHAP explanations, and visualization plots to help
understand model performance and feature importance.

The script supports evaluating individual models or all models in the models directory.
For cross-regional models, it calculates metrics for each train-test region pair.
"""
import os
import sys
import glob
import json
import argparse
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any

# For metrics and plots
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, 
    precision_recall_curve, roc_curve, confusion_matrix,
    classification_report
)

# Import SHAP if available
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    
# Optional XGBoost import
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
logger = logging.getLogger('evaluate')

# Read the file first
def make_predictions(features_path, model_path, target_col, output_path):
    """
    Make predictions using a trained model and save them.
    
    Args:
        features_path: Path to the feature data
        model_path: Path to the saved model
        target_col: Target column name
        output_path: Path to save predictions
    """
    logger.info(f"Loading features from {features_path}")
    features = pd.read_parquet(features_path)
    
    # Check if is_test column exists, add it if not (for backward compatibility)
    if 'is_test' not in features.columns:
        features['is_test'] = False
        logger.warning("is_test column not found in features, setting all to False")
    
    logger.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    
    X = features.drop([target_col], axis=1, errors='ignore')
    
    # Store is_test column
    is_test = X['is_test']
    X_pred = X.drop(['is_test'], axis=1)
    
    logger.info(f"Making predictions for {len(X_pred)} samples")
    y_pred_proba = model.predict_proba(X_pred)
    y_pred = model.predict(X_pred)
    
    # Create predictions dataframe
    predictions = pd.DataFrame()
    predictions[target_col] = y_pred
    predictions[f"{target_col}_proba"] = y_pred_proba[:, 1]
    predictions['zipcode'] = features['zipcode']
    predictions['is_test'] = is_test
    
    # Add any geographical columns that might be present for visualization
    for col in ['latitude', 'longitude', 'city', 'state_id', 'county_fips']:
        if col in features.columns:
            predictions[col] = features[col]
    
    logger.info(f"Saving predictions to {output_path}")
    predictions.to_parquet(output_path)
    logger.info(f"Predictions saved with {len(predictions)} rows")
    return predictions

# Add functions from 04_evaluate.py below
def load_config() -> Tuple[Dict, Dict]:
    """Load configuration from paths.yaml and params.yaml"""
    import yaml
    try:
        with open("configs/paths.yaml", "r") as f:
            paths = yaml.safe_load(f)
        with open("configs/params.yaml", "r") as f:
            params = yaml.safe_load(f)
        return paths, params
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        raise

def find_models(model_path: Optional[str] = None) -> List[str]:
    """
    Find model files to evaluate
    
    Args:
        model_path: Path to a specific model or directory
        
    Returns:
        List of model paths to evaluate
    """
    # If specific model path is provided
    if model_path:
        model_path = Path(model_path)
        if model_path.exists():
            if model_path.is_file():
                return [str(model_path)]
            elif model_path.is_dir():
                # Find all model files in directory
                model_files = []
                for ext in ['.joblib', '.pkl']:
                    model_files.extend(glob.glob(str(model_path / f"*{ext}")))
                return sorted(model_files)
        else:
            logger.error(f"Model path does not exist: {model_path}")
            return []
    
    # If no path is provided, find all models in the models/ directory
    models_dir = Path("models")
    if not models_dir.exists():
        logger.error("Models directory not found")
        return []
    
    # Find all model files
    model_files = []
    for ext in ['.joblib', '.pkl']:
        model_files.extend(glob.glob(str(models_dir / f"*{ext}")))
    
    return sorted(model_files)

def load_model_and_metadata(model_path: str) -> Tuple[Any, Dict, str]:
    """
    Load a trained model and its metadata
    
    Args:
        model_path: Path to the model file
        
    Returns:
        model: The loaded model
        metadata: Dictionary of model metadata (empty if not found)
        model_type: Type of model ('xgb', 'rf', or 'mlp')
    """
    model_path = Path(model_path)
    
    # Load model
    try:
        model = joblib.load(model_path)
        logger.info(f"Loaded model from {model_path}")
    except Exception as e:
        logger.error(f"Error loading model {model_path}: {e}")
        raise
    
    # Try to load metadata (metrics) if it exists
    metadata = {}
    metrics_path = model_path.with_name(f"{model_path.stem}_metrics.json")
    try:
        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                metadata = json.load(f)
            logger.info(f"Loaded metadata from {metrics_path}")
    except Exception as e:
        logger.warning(f"Could not load metadata from {metrics_path}: {e}")
    
    # Determine model type from filename or model class
    model_type = 'unknown'
    if 'xgb' in model_path.name.lower():
        model_type = 'xgb'
    elif 'rf' in model_path.name.lower():
        model_type = 'rf'
    elif 'mlp' in model_path.name.lower():
        model_type = 'mlp'
    else:
        # Try to infer from model class
        model_class = model.__class__.__name__.lower()
        if 'xgb' in model_class:
            model_type = 'xgb'
        elif 'forest' in model_class:
            model_type = 'rf'
        elif 'mlp' in model_class:
            model_type = 'mlp'
    
    return model, metadata, model_type

def load_feature_data(paths: Dict) -> pd.DataFrame:
    """
    Load feature data from parquet file
    
    Args:
        paths: Dictionary of paths from config
        
    Returns:
        Feature dataframe
    """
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
    metadata: Optional[Dict] = None,
    keep_cols: List[str] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Preprocess data for model evaluation
    
    Args:
        df: Feature dataframe
        target_col: Target column name
        metadata: Model metadata (used for cross-region evaluation)
        keep_cols: Columns to keep even if they're non-numeric
        
    Returns:
        X: Feature dataframe
        y: Target series
    """
    logger.info("Preprocessing data for evaluation")
    
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Check if target column exists
    if target_col not in df.columns:
        error_msg = f"Target column '{target_col}' not found in feature data"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    # Extract target variable
    y = df[target_col]
    
    # Remove non-feature columns
    non_feature_cols = ['zipcode', target_col]
    X = df.drop(columns=[col for col in non_feature_cols if col in df.columns])
    
    # Handle object/categorical columns
    object_cols = X.select_dtypes(include=['object']).columns.tolist()
    if object_cols:
        cols_to_drop = [col for col in object_cols if keep_cols is None or col not in keep_cols]
        if cols_to_drop:
            logger.info(f"Dropping object columns: {cols_to_drop}")
            X = X.drop(columns=cols_to_drop)
    
    # Handle cross-region filtering if metadata contains region info
    if metadata and 'cross_region' in metadata:
        if 'city' in X.columns:
            # Parse region info from metadata
            try:
                region_str = metadata.get('cross_region', '')
                train_region, test_region = region_str.split('_to_')
                logger.info(f"Cross-region evaluation: train on {train_region}, test on {test_region}")
                
                # Filter for test region only
                test_cities = [city for city in X['city'].unique() 
                               if test_region.lower() in city.lower()]
                
                mask = X['city'].isin(test_cities)
                X = X[mask]
                y = y[mask]
                
                logger.info(f"Filtered to {len(X)} samples from test region {test_region}")
                
                # Remove city column after filtering
                if 'city' in X.columns:
                    X = X.drop(columns=['city'])
            except Exception as e:
                logger.warning(f"Could not filter for cross-region: {e}")
    
    logger.info(f"Preprocessed data: X shape {X.shape}, y shape {y.shape}")
    return X, y

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    """
    Calculate evaluation metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_prob),
        'pr_auc': average_precision_score(y_true, y_prob),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }
    
    # Log metrics
    logger.info("Evaluation metrics:")
    logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"  Precision (store class): {metrics['precision']:.4f}")
    logger.info(f"  Recall (store class): {metrics['recall']:.4f}")
    logger.info(f"  F1 Score (store class): {metrics['f1']:.4f}")
    logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    logger.info(f"  PR-AUC: {metrics['pr_auc']:.4f}")
    
    return metrics

def generate_plots(
    model_name: str, 
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    y_prob: np.ndarray, 
    output_dir: Path
) -> Dict[str, str]:
    """
    Generate evaluation plots
    
    Args:
        model_name: Name of the model
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities
        output_dir: Output directory for plots
        
    Returns:
        Dictionary mapping plot types to file paths
    """
    plot_paths = {}
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Confusion matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Store', 'Store'],
                    yticklabels=['No Store', 'Store'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'Confusion Matrix - {model_name}')
        
        cm_path = output_dir / f"{model_name}_confusion_matrix.png"
        plt.savefig(cm_path)
        plt.close()
        plot_paths['confusion_matrix'] = str(cm_path)
        logger.info(f"Saved confusion matrix to {cm_path}")
        
        # ROC curve
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        
        roc_path = output_dir / f"{model_name}_roc_curve.png"
        plt.savefig(roc_path)
        plt.close()
        plot_paths['roc_curve'] = str(roc_path)
        logger.info(f"Saved ROC curve to {roc_path}")
        
        # Precision-Recall curve
        plt.figure(figsize=(8, 6))
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        
        plt.plot(recall, precision, color='green', lw=2,
                 label=f'PR curve (area = {pr_auc:.2f})')
        plt.axhline(y=np.sum(y_true) / len(y_true), color='navy', 
                   linestyle='--', label='Baseline')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend(loc="lower left")
        
        pr_path = output_dir / f"{model_name}_pr_curve.png"
        plt.savefig(pr_path)
        plt.close()
        plot_paths['pr_curve'] = str(pr_path)
        logger.info(f"Saved Precision-Recall curve to {pr_path}")
        
    except Exception as e:
        logger.error(f"Error generating plots: {e}")
    
    return plot_paths

def generate_shap_plots(
    model: Any, 
    X: pd.DataFrame, 
    model_type: str,
    model_name: str, 
    output_dir: Path,
    sample_size: int = 500  # Limit sample size for faster SHAP computation
) -> Dict[str, str]:
    """
    Generate SHAP explanation plots
    
    Args:
        model: Trained model
        X: Feature dataframe
        model_type: Type of model ('xgb', 'rf', 'mlp')
        model_name: Name of the model
        output_dir: Output directory for plots
        sample_size: Number of samples to use for SHAP computation
        
    Returns:
        Dictionary mapping plot types to file paths
    """
    if not SHAP_AVAILABLE:
        logger.warning("SHAP is not installed. Skip SHAP plots.")
        return {}
    
    logger.info("Generating SHAP plots")
    plot_paths = {}
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Sample data for SHAP analysis to speed up computation
        if len(X) > sample_size:
            logger.info(f"Using {sample_size} samples for SHAP computation")
            X_sample = X.sample(sample_size, random_state=42)
        else:
            X_sample = X
        
        # Create SHAP explainer based on model type
        if model_type == 'xgb':
            explainer = shap.TreeExplainer(model)
        elif model_type == 'rf':
            explainer = shap.TreeExplainer(model)
        elif model_type == 'mlp':
            # For MLP, use KernelExplainer with a background dataset
            background = shap.kmeans(X_sample, 10)  # Use k-means to summarize data
            explainer = shap.KernelExplainer(model.predict_proba, background)
        else:
            logger.warning(f"Unknown model type for SHAP: {model_type}")
            return {}
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(X_sample)
        
        # For classification models with 2 classes, take the 2nd class (positive class)
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values = shap_values[1]
        
        # Generate summary plot
        plt.figure(figsize=(10, 10))
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.tight_layout()
        
        summary_path = output_dir / f"{model_name}_shap_summary.png"
        plt.savefig(summary_path)
        plt.close()
        plot_paths['shap_summary'] = str(summary_path)
        logger.info(f"Saved SHAP summary plot to {summary_path}")
        
        # Generate bar plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
        plt.tight_layout()
        
        bar_path = output_dir / f"{model_name}_shap_bar.png"
        plt.savefig(bar_path)
        plt.close()
        plot_paths['shap_bar'] = str(bar_path)
        logger.info(f"Saved SHAP bar plot to {bar_path}")
        
        # Generate dependence plots for top features
        feature_importances = np.abs(shap_values).mean(0)
        top_features_idx = np.argsort(-feature_importances)[:4]  # Top 4 features
        
        for i, idx in enumerate(top_features_idx):
            feature_name = X_sample.columns[idx]
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(idx, shap_values, X_sample, show=False)
            plt.tight_layout()
            
            dep_path = output_dir / f"{model_name}_shap_dependence_{i}_{feature_name}.png"
            plt.savefig(dep_path)
            plt.close()
            plot_paths[f'shap_dependence_{i}'] = str(dep_path)
            logger.info(f"Saved SHAP dependence plot for {feature_name} to {dep_path}")
        
        # Generate individual force plots for a few examples
        for i in range(min(3, len(X_sample))):
            plt.figure(figsize=(20, 3))
            shap.force_plot(
                explainer.expected_value[1] if isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value,
                shap_values[i, :],
                X_sample.iloc[i, :],
                matplotlib=True,
                show=False
            )
            
            force_path = output_dir / f"{model_name}_shap_force_{i}.png"
            plt.savefig(force_path, bbox_inches='tight')
            plt.close()
            plot_paths[f'shap_force_{i}'] = str(force_path)
            logger.info(f"Saved SHAP force plot for sample {i} to {force_path}")
    
    except Exception as e:
        logger.error(f"Error generating SHAP plots: {e}")
    
    return plot_paths

def evaluate_model(model_path: str, paths: Dict) -> Dict:
    """
    Evaluate a model and generate metrics and plots
    
    Args:
        model_path: Path to the model file
        paths: Dictionary of paths from config
        
    Returns:
        Dictionary of evaluation results
    """
    logger.info(f"Evaluating model: {model_path}")
    
    # Load model and metadata
    try:
        model, metadata, model_type = load_model_and_metadata(model_path)
    except Exception as e:
        logger.error(f"Failed to load model {model_path}: {e}")
        return {"error": str(e)}
    
    # Load feature data
    try:
        feature_data = load_feature_data(paths)
    except Exception as e:
        logger.error(f"Failed to load feature data: {e}")
        return {"error": str(e)}
    
    # Check if this is a cross-region model
    is_cross_region = 'cross_' in Path(model_path).name
    
    # Handle cross-region evaluation differently
    keep_cols = ['city'] if is_cross_region else None
    
    # Preprocess data
    try:
        X, y = preprocess_data(
            feature_data, 
            metadata=metadata if is_cross_region else None,
            keep_cols=keep_cols
        )
    except Exception as e:
        logger.error(f"Failed to preprocess data: {e}")
        return {"error": str(e)}
    
    # Scale features (only numeric ones)
    from sklearn.preprocessing import StandardScaler
    try:
        # Only scale numeric columns
        numeric_cols = X.select_dtypes(include='number').columns
        if len(numeric_cols) > 0:
            scaler = StandardScaler()
            X_scaled = X.copy()
            X_scaled[numeric_cols] = scaler.fit_transform(X[numeric_cols])
        else:
            X_scaled = X
    except Exception as e:
        logger.error(f"Failed to scale features: {e}")
        return {"error": str(e)}
    
    # Make predictions
    try:
        y_pred = model.predict(X_scaled)
        
        # Get probabilities (for ROC/PR curves)
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_scaled)[:, 1]
        else:
            # If model doesn't have predict_proba, use decision function if available
            if hasattr(model, 'decision_function'):
                y_prob = model.decision_function(X_scaled)
            else:
                # Fall back to binary predictions
                logger.warning("Model doesn't support probability predictions. Using binary predictions.")
                y_prob = y_pred
    except Exception as e:
        logger.error(f"Failed to make predictions: {e}")
        return {"error": str(e)}
    
    # Calculate metrics
    try:
        metrics = calculate_metrics(y, y_pred, y_prob)
    except Exception as e:
        logger.error(f"Failed to calculate metrics: {e}")
        return {"error": str(e)}
    
    # Get model name for plots
    model_name = Path(model_path).stem
    
    # Create output directories for plots
    plots_dir = Path('evaluation/plots')
    
    # Generate evaluation plots
    try:
        plot_paths = generate_plots(model_name, y, y_pred, y_prob, plots_dir)
        metrics['plot_paths'] = plot_paths
    except Exception as e:
        logger.error(f"Failed to generate plots: {e}")
        metrics['plot_paths'] = {}
    
    # Generate SHAP plots
    try:
        shap_dir = Path('evaluation/shap')
        shap_plot_paths = generate_shap_plots(model, X_scaled, model_type, model_name, shap_dir)
        metrics['shap_plot_paths'] = shap_plot_paths
    except Exception as e:
        logger.error(f"Failed to generate SHAP plots: {e}")
        metrics['shap_plot_paths'] = {}
    
    # Add model metadata
    metrics['model_path'] = model_path
    metrics['model_type'] = model_type
    metrics['model_name'] = model_name
    
    return metrics

def save_evaluation_results(results: Dict, is_single_model: bool = True) -> str:
    """
    Save evaluation results to a JSON file
    
    Args:
        results: Evaluation results
        is_single_model: Whether this is a single model evaluation or multiple models
        
    Returns:
        Path to the saved results file
    """
    # Create timestamp for output file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create output directory if it doesn't exist
    output_dir = Path('evaluation')
    os.makedirs(output_dir, exist_ok=True)
    
    if is_single_model:
        # For single model, use the model name in the filename
        model_name = results.get('model_name', 'unknown')
        output_path = output_dir / f"{model_name}_evaluation.json"
    else:
        # For multiple models, use a timestamp
        output_path = output_dir / f"all_models_evaluation_{timestamp}.json"
        
    # Save results to file
    try:
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved evaluation results to {output_path}")
        return str(output_path)
    except Exception as e:
        logger.error(f"Error saving evaluation results: {e}")
        return ""

def main():
    """Main function to run the evaluation"""
    parser = argparse.ArgumentParser(
        description='Evaluate Walmart location prediction models.'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        help='Path to a specific model or directory of models to evaluate'
    )
    parser.add_argument(
        '--all_models',
        action='store_true',
        help='Evaluate all models in the models directory'
    )
    
    args = parser.parse_args()
    
    logger.info("Starting model evaluation process")
    
    if args.model_path:
        logger.info(f"Evaluating model at {args.model_path}")
        model_paths = find_models(args.model_path)
    elif args.all_models:
        logger.info("Evaluating all models")
        model_paths = find_models()
    else:
        logger.info("No model specified. Evaluating most recent model.")
        model_paths = find_models()
        if model_paths:
            model_paths = [model_paths[-1]]  # Get the most recent model
            logger.info(f"Using most recent model: {model_paths[0]}")
    
    if not model_paths:
        logger.error("No models found to evaluate")
        sys.exit(1)
    
    # Load configuration
    paths, _ = load_config()
    
    if len(model_paths) == 1:
        # Evaluate a single model
        results = evaluate_model(model_paths[0], paths)
        save_evaluation_results(results, is_single_model=True)
    else:
        # Evaluate multiple models
        logger.info(f"Found {len(model_paths)} models to evaluate")
        all_results = {"models": []}
        
        for model_path in model_paths:
            logger.info(f"Evaluating model: {model_path}")
            results = evaluate_model(model_path, paths)
            all_results["models"].append(results)
        
        save_evaluation_results(all_results, is_single_model=False)
    
    logger.info("Evaluation completed successfully")

if __name__ == "__main__":
    from datetime import datetime
    main() 