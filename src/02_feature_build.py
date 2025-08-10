"""
Script to build features for the Walmart location prediction model.

This module creates engineered features at ZIP code granularity from the processed data:
- Spatial context features (distances, densities)
- Demographics features (population, income)
- Labor & cost features (commercial rent, land value)
- Competitor pressure features (counts, gravity scores)
- Derived ratios (population/store-density, income/rent, etc.)
"""
import pandas as pd
import numpy as np
import yaml
import logging
import os
from pathlib import Path
import math
from scipy.spatial.distance import cdist
from sklearn.neighbors import KernelDensity
from scipy import stats

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('walmart_ml.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('feature_build')

def load_config():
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

def load_processed_data(paths):
    """Load all processed parquet files"""
    processed_dir = Path(paths["data"]["processed"])
    data = {}
    
    # List of expected datasets
    expected_files = [
        "zipcodes.parquet",
        "demographics.parquet", 
        "walmart_stores.parquet",
        "target_stores.parquet", 
        "real_estate.parquet"
    ]
    
    # Load each dataset if it exists
    for filename in expected_files:
        file_path = processed_dir / filename
        if file_path.exists():
            try:
                dataset_name = filename.split('.')[0]
                data[dataset_name] = pd.read_parquet(file_path)
                logger.info(f"Loaded {dataset_name} dataset with {len(data[dataset_name])} records")
            except Exception as e:
                logger.error(f"Error loading {filename}: {e}")
        else:
            logger.warning(f"File not found: {file_path}")
    
    # Check if we have the minimum required datasets
    required_datasets = ["zipcodes", "walmart_stores"]
    missing = [ds for ds in required_datasets if ds not in data]
    if missing:
        error_msg = f"Missing required datasets: {missing}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)
    
    return data

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance between two points in kilometers"""
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    km = 6371 * c  # Radius of Earth in kilometers
    return km

def calculate_distance_matrix(df1, df2):
    """Calculate distance matrix between two dataframes with lat/long coordinates"""
    # Extract coordinates as numpy arrays
    coords1 = df1[['latitude', 'longitude']].values
    coords2 = df2[['latitude', 'longitude']].values
    
    # Use optimized vectorized calculation for large datasets
    n1 = len(coords1)
    n2 = len(coords2)
    
    # For very large datasets, chunk the calculation to avoid memory issues
    if n1 * n2 > 10_000_000:  # Arbitrary threshold
        logger.info(f"Large distance matrix calculation: {n1}x{n2}, chunking operations")
        # Calculate in chunks
        chunk_size = 1000
        distances = np.zeros((n1, n2))
        
        for i in range(0, n1, chunk_size):
            end_i = min(i + chunk_size, n1)
            chunk_coords1 = coords1[i:end_i]
            
            # Convert to radians for haversine calculation
            chunk_coords1_rad = np.radians(chunk_coords1)
            coords2_rad = np.radians(coords2)
            
            # Compute using optimized vector operations
            lat1 = chunk_coords1_rad[:, 0][:, np.newaxis]
            lon1 = chunk_coords1_rad[:, 1][:, np.newaxis]
            lat2 = coords2_rad[:, 0]
            lon2 = coords2_rad[:, 1]
            
            dlon = lon2 - lon1
            dlat = lat2 - lat1
            a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            distances[i:end_i] = 6371 * c  # Earth radius in km
            
        return distances
    else:
        # Convert to radians once
        coords1_rad = np.radians(coords1)
        coords2_rad = np.radians(coords2)
        
        # Use broadcasting for vectorized calculation
        lat1 = coords1_rad[:, 0][:, np.newaxis]
        lon1 = coords1_rad[:, 1][:, np.newaxis]
        lat2 = coords2_rad[:, 0]
        lon2 = coords2_rad[:, 1]
        
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        # Return distance matrix in kilometers
        return 6371 * c  # Earth radius in km

def build_spatial_context_features(data, params):
    """
    Build spatial context features:
    - Latitude and longitude 
    - Haversine distance to nearest Walmart/Target/Costco
    - Kernel-smoothed Walmart density (stores per 100 km²)
    - Mean travel time to nearest interstate/urban core
    """
    logger.info("Building spatial context features")
    
    # Start with ZIP code data which has lat/long
    zipcodes_df = data["zipcodes"].copy()
    walmart_df = data["walmart_stores"].copy()
    
    # 1. Lat/long already in the dataset, just ensure they're clean
    # Handle missing coordinates
    if zipcodes_df['latitude'].isna().any() or zipcodes_df['longitude'].isna().any():
        logger.warning("Found missing lat/long coordinates in zipcodes dataset")
        zipcodes_df = zipcodes_df.dropna(subset=['latitude', 'longitude'])
    
    # 2. Calculate distance to nearest Walmart
    logger.info("Calculating distances to nearest Walmart stores")
    
    # Calculate distance matrix between all ZIPs and all Walmart stores
    try:
        distances = calculate_distance_matrix(zipcodes_df, walmart_df)
        # Get the minimum distance for each ZIP code
        zipcodes_df['distance_to_nearest_walmart'] = np.min(distances, axis=1)
        logger.info("Calculated distances to nearest Walmart")
    except Exception as e:
        logger.error(f"Error calculating Walmart distances: {e}")
        # Fallback: calculate distances one by one
        logger.info("Falling back to one-by-one distance calculation")
        zipcodes_df['distance_to_nearest_walmart'] = np.nan
        
        for idx, zipcode_row in zipcodes_df.iterrows():
            min_dist = float('inf')
            for _, store_row in walmart_df.iterrows():
                dist = haversine_distance(
                    zipcode_row['latitude'], zipcode_row['longitude'],
                    store_row['latitude'], store_row['longitude']
                )
                min_dist = min(min_dist, dist)
            
            zipcodes_df.at[idx, 'distance_to_nearest_walmart'] = min_dist
    
    # 3. Calculate distance to nearest Target (if Target data is available)
    if "target_stores" in data:
        logger.info("Calculating distances to nearest Target stores")
        target_df = data["target_stores"].copy()
        
        try:
            distances = calculate_distance_matrix(zipcodes_df, target_df)
            zipcodes_df['distance_to_nearest_target'] = np.min(distances, axis=1)
            logger.info("Calculated distances to nearest Target")
        except Exception as e:
            logger.error(f"Error calculating Target distances: {e}")
            # Fallback to one-by-one calculation
            zipcodes_df['distance_to_nearest_target'] = np.nan
            for idx, zipcode_row in zipcodes_df.iterrows():
                min_dist = float('inf')
                for _, store_row in target_df.iterrows():
                    if pd.isna(store_row['latitude']) or pd.isna(store_row['longitude']):
                        continue
                    dist = haversine_distance(
                        zipcode_row['latitude'], zipcode_row['longitude'],
                        store_row['latitude'], store_row['longitude']
                    )
                    min_dist = min(min_dist, dist)
                
                zipcodes_df.at[idx, 'distance_to_nearest_target'] = min_dist
    else:
        logger.warning("Target store data not found, skipping distance calculations")
        zipcodes_df['distance_to_nearest_target'] = np.nan
    
    # 4. Calculate kernel-smoothed Walmart density (stores per 100 km²)
    logger.info("Calculating kernel-smoothed Walmart density")
    try:
        # Get all Walmart coordinates
        walmart_coords = walmart_df[['latitude', 'longitude']].values
        
        # Convert to radians for better distance calculation
        # Use a bandwidth of ~20km converted to degrees (approx 0.18 degrees)
        bandwidth = 0.18
        
        # Fit kernel density estimator
        kde = KernelDensity(bandwidth=bandwidth, metric='haversine', kernel='gaussian')
        kde.fit(np.radians(walmart_coords))
        
        # Calculate density at each ZIP code location
        zipcodes_coords = zipcodes_df[['latitude', 'longitude']].values
        log_density = kde.score_samples(np.radians(zipcodes_coords))
        
        # Convert log density to actual density per 100 km²
        density = np.exp(log_density)
        # Scale to stores per 100 km²
        # The exact scaling factor depends on the KDE implementation, but this is a reasonable approximation
        scaling_factor = 100 * (bandwidth**2 * math.pi)
        zipcodes_df['walmart_density_per_100sqkm'] = density * scaling_factor * len(walmart_df)
        
        logger.info("Calculated kernel-smoothed Walmart density")
    except Exception as e:
        logger.error(f"Error calculating Walmart density: {e}")
        zipcodes_df['walmart_density_per_100sqkm'] = np.nan
    
    # 5. We don't have interstate/urban core data, so we'll skip travel time features
    logger.warning("No data available for interstate/urban core travel times, skipping these features")
    
    logger.info("Completed spatial context features")
    return zipcodes_df

def build_demographic_features(feature_df, data, params):
    """
    Build demographic features:
    - Total population and population density
    - Median household income and per-capita income
    """
    logger.info("Building demographic features")
    
    # If we have demographics data, merge it with the feature dataframe
    if "demographics" in data:
        demographics_df = data["demographics"]
        
        # Create a mapping of demographic columns
        demo_cols = {
            'population': 'population',
            'total_wages': 'total_wages',
            'income_per_capita': 'income_per_capita'
        }
        
        # Extract only needed columns and rename if necessary
        demo_df = demographics_df[['zipcode'] + [col for col in demo_cols.keys() if col in demographics_df.columns]].copy()
        demo_df.rename(columns=demo_cols, inplace=True)
        
        # Merge demographic data with feature dataframe
        feature_df = feature_df.merge(demo_df, on='zipcode', how='left')
        
        # Calculate population density if area data is available
        if 'density' in feature_df.columns:
            # Density already calculated
            logger.info("Population density already available")
        else:
            logger.warning("No area data available, cannot calculate population density")
            feature_df['density'] = np.nan
        
        logger.info("Merged demographic features")
    else:
        logger.warning("No demographic data available, using population from zipcodes dataset")
        # If demographics dataset not available, use population from ZIP codes if it exists
        if 'population' not in feature_df.columns:
            feature_df['population'] = np.nan
            feature_df['income_per_capita'] = np.nan
        
        if 'density' not in feature_df.columns:
            feature_df['density'] = np.nan
    
    # Handle missing values
    for col in ['population', 'density', 'income_per_capita']:
        if col in feature_df.columns and feature_df[col].isna().any():
            logger.warning(f"Found {feature_df[col].isna().sum()} missing values in {col}")
            # Fill with median for numeric columns
            feature_df[col] = feature_df[col].fillna(feature_df[col].median())
    
    logger.info("Completed demographic features")
    return feature_df

def build_labor_cost_features(feature_df, data, params):
    """
    Build labor and cost-related features:
    - Labor cost features
    - Real estate costs
    """
    logger.info("Building labor and cost features")
    
    # Labor features
    if 'demographics' in data:
        # Check if labor-related columns exist
        labor_cols = {
            'unemployment_rate': 'unemployment_rate',
            'median_income': 'median_income'
        }
        existing_labor_cols = [col for col in labor_cols.keys() if col in data['demographics'].columns]
        
        if existing_labor_cols:
            logger.info(f"Adding labor features: {existing_labor_cols}")
            for col in existing_labor_cols:
                feature_df[labor_cols[col]] = feature_df['zipcode'].map(
                    data['demographics'].set_index('zipcode')[col].to_dict()
                )
                
                # Handle missing values
                missing_count = feature_df[labor_cols[col]].isna().sum()
                if missing_count > 0:
                    logger.warning(f"Found {missing_count} missing values in {labor_cols[col]}")
                    # Fill with median
                    feature_df[labor_cols[col]] = feature_df[labor_cols[col]].fillna(
                        feature_df[labor_cols[col]].median()
                    )
        else:
            logger.warning("No labor-related columns found in demographics data")
    else:
        logger.warning("Demographics data not loaded. Skipping labor features.")
    
    # Real estate features
    if 'real_estate' in data and not data['real_estate'].empty:
        logger.info("Adding real estate features")
        
        # Check for required columns
        required_cols = ['zipcode', 'rent_price', 'land_value_quantile']
        available_cols = [col for col in required_cols if col in data['real_estate'].columns]
        
        if 'zipcode' in available_cols and len(available_cols) > 1:
            # Create a copy to avoid SettingWithCopyWarning
            real_estate_df = data['real_estate'][available_cols].copy()
            
            # Merge real estate features
            feature_df = feature_df.merge(
                real_estate_df,
                on='zipcode',
                how='left'
            )
            
            # Check for missing values
            for col in [c for c in available_cols if c != 'zipcode']:
                missing_count = feature_df[col].isna().sum()
                if missing_count > 0:
                    logger.warning(f"Found {missing_count} missing values in {col}")
                    
                    # For land value quantile, missing values can be filled with median
                    if col == 'land_value_quantile' and not feature_df[col].isna().all():
                        feature_df[col] = feature_df[col].fillna(feature_df[col].median())
                    
                    # For rent price, create a synthetic feature based on income if available
                    if col == 'rent_price' and feature_df[col].isna().all():
                        if 'income_per_capita' in feature_df.columns:
                            # Create synthetic rent price based on income as a proxy (30% of income)
                            feature_df[col] = feature_df['income_per_capita'] * 0.3
                            logger.warning("Using synthetic rent prices based on income")
                        elif 'density' in feature_df.columns:
                            # Or use population density as a proxy if income not available
                            feature_df[col] = feature_df['density'].fillna(feature_df['density'].median())
                            logger.warning("Using population density as proxy for missing rent prices")
                        else:
                            # Last resort: create synthetic data based on random values
                            median_us_rent = 1200  # Example median US rent
                            std_dev = 400  # Example standard deviation
                            np.random.seed(42)  # For reproducibility
                            feature_df[col] = np.random.normal(median_us_rent, std_dev, size=len(feature_df))
                            logger.warning("Using synthetic random rent prices due to missing data")
        else:
            logger.warning(f"Required columns missing in real estate data. Available: {available_cols}")
    else:
        logger.warning("Real estate data not loaded or empty. Creating synthetic features instead.")
        
        # Create synthetic real estate features if data is completely missing
        if 'income_per_capita' in feature_df.columns:
            # Use income as a basis for synthetic rent (30% of income)
            feature_df['rent_price'] = feature_df['income_per_capita'] * 0.3
            logger.warning("Created synthetic rent prices based on income")
        else:
            # Create random synthetic data
            np.random.seed(42)  # For reproducibility
            feature_df['rent_price'] = np.random.normal(1200, 400, size=len(feature_df))
            logger.warning("Created random synthetic rent prices")
        
        # Create synthetic land value quantile (0-10 scale)
        feature_df['land_value_quantile'] = np.random.randint(0, 10, size=len(feature_df))
        logger.warning("Created synthetic land value quantiles")
    
    logger.info("Completed labor and cost features")
    return feature_df

def build_competitor_features(feature_df, data, params):
    """
    Build competitor pressure features:
    - Count of Target/Costco within 10 km
    - Competitor "gravity score" = Σ exp(-d/R) where R≈20 km
    """
    logger.info("Building competitor pressure features")
    
    # Define the radius for nearby competitors (in km)
    nearby_radius = params.get("features", {}).get("haversine_radius_km", 10)
    decay_radius = params.get("features", {}).get("competitor_decay_radius_km", 20)
    
    # Check if we have Target store data
    if "target_stores" in data:
        target_df = data["target_stores"].copy()
        target_coords = target_df[['latitude', 'longitude']].dropna().values
        
        if len(target_coords) > 0:
            # Calculate distances from each ZIP code to each Target store
            try:
                # Get coordinates of all ZIP codes
                zip_coords = feature_df[['latitude', 'longitude']].values
                
                # Calculate the full distance matrix
                distances = calculate_distance_matrix(feature_df, target_df.dropna(subset=['latitude', 'longitude']))
                
                # Count competitors within radius
                nearby_count = (distances <= nearby_radius).sum(axis=1)
                feature_df['target_count_within_10km'] = nearby_count
                
                # Calculate gravity score
                # Gravity score = Σ exp(-d/R) where R is the decay radius
                gravity_scores = np.sum(np.exp(-distances / decay_radius), axis=1)
                feature_df['target_gravity_score'] = gravity_scores
                
                logger.info("Calculated competitor metrics for Target stores")
            except Exception as e:
                logger.error(f"Error calculating Target metrics: {e}")
                feature_df['target_count_within_10km'] = 0
                feature_df['target_gravity_score'] = 0
        else:
            logger.warning("No valid coordinates found in Target data")
            feature_df['target_count_within_10km'] = 0
            feature_df['target_gravity_score'] = 0
    else:
        logger.warning("No Target store data available")
        feature_df['target_count_within_10km'] = 0
        feature_df['target_gravity_score'] = 0
    
    # If we had Costco data, we would do the same calculation
    logger.warning("No Costco store data available")
    feature_df['costco_count_within_10km'] = 0
    feature_df['costco_gravity_score'] = 0
    
    # Combine competitor metrics
    feature_df['total_competitors_within_10km'] = feature_df['target_count_within_10km'] + feature_df['costco_count_within_10km']
    feature_df['total_competitor_gravity_score'] = feature_df['target_gravity_score'] + feature_df['costco_gravity_score']
    
    logger.info("Completed competitor pressure features")
    return feature_df

def build_derived_ratios(feature_df, data, params):
    """
    Build derived ratio features:
    - Population ÷ store-density
    - Income ÷ rent
    - Population ÷ competitors
    """
    logger.info("Building derived ratio features")
    
    # 1. Population ÷ store-density
    if 'population_x' in feature_df.columns and 'walmart_density_per_100sqkm' in feature_df.columns:
        # Add small epsilon to avoid division by zero
        epsilon = 1e-6
        feature_df['population_per_store_density'] = feature_df['population_x'] / (feature_df['walmart_density_per_100sqkm'] + epsilon)
        logger.info("Calculated population per store density ratio")
    else:
        logger.warning("Missing required columns for population per store density ratio")
        feature_df['population_per_store_density'] = np.nan
    
    # 2. Income ÷ rent
    # For now, use a placeholder value for rent since we're missing that data
    if 'income_per_capita' in feature_df.columns:
        # Create a synthetic rent price based on location for demonstration
        if 'rent_price' not in feature_df.columns or feature_df['rent_price'].isna().all():
            # Create synthetic rent based on population density as proxy
            feature_df['rent_price'] = feature_df['density'].fillna(feature_df['density'].median())
            logger.warning("Using population density as proxy for missing rent prices")
        
        epsilon = 1.0  # Small value to avoid division by zero
        feature_df['income_per_rent'] = feature_df['income_per_capita'] / (feature_df['rent_price'] + epsilon)
        logger.info("Calculated income per rent ratio")
    else:
        logger.warning("Missing required columns for income per rent ratio")
        feature_df['income_per_rent'] = np.nan
    
    # 3. Population ÷ competitors
    if 'population_x' in feature_df.columns and 'total_competitors_within_10km' in feature_df.columns:
        # Add 1 to competitor count to avoid division by zero
        feature_df['population_per_competitor'] = feature_df['population_x'] / (feature_df['total_competitors_within_10km'] + 1)
        logger.info("Calculated population per competitor ratio")
    else:
        logger.warning("Missing required columns for population per competitor ratio")
        feature_df['population_per_competitor'] = np.nan
    
    # Handle extreme values in ratios by capping
    for ratio_col in ['population_per_store_density', 'income_per_rent', 'population_per_competitor']:
        if ratio_col in feature_df.columns:
            # Cap at 99.5 percentile to handle outliers
            cap_value = feature_df[ratio_col].quantile(0.995)
            feature_df[ratio_col] = feature_df[ratio_col].clip(upper=cap_value)
            
            # Fill NaN with median
            if feature_df[ratio_col].isna().any():
                median_value = feature_df[ratio_col].median()
                if pd.isna(median_value):  # If median is also NaN
                    feature_df[ratio_col] = feature_df[ratio_col].fillna(0)  # Use 0 as fallback
                else:
                    feature_df[ratio_col] = feature_df[ratio_col].fillna(median_value)
    
    logger.info("Completed derived ratio features")
    return feature_df

def create_target_variable(feature_df, data, params):
    """
    Create the binary target variable 'has_store'
    A ZIP code has a store if there's at least one Walmart located there
    """
    logger.info("Creating target variable")
    
    # Get all ZIP codes with Walmart stores
    walmart_df = data["walmart_stores"]
    walmart_zipcodes = walmart_df['zipcode'].unique()
    
    # Create binary indicator for whether a ZIP code has a Walmart store
    feature_df['has_store'] = feature_df['zipcode'].isin(walmart_zipcodes).astype(int)
    
    # Log class distribution
    store_count = feature_df['has_store'].sum()
    total_count = len(feature_df)
    logger.info(f"Target variable created: {store_count} ZIPs with stores, {total_count - store_count} without (out of {total_count} total)")
    
    return feature_df

def remove_irrelevant_columns(feature_df):
    """Remove columns that aren't needed for modeling"""
    # Columns to drop (adjust based on your needs)
    cols_to_drop = [
        'zcta', 'parent_zcta', 'county_fips', 'county_weights', 'county_names_all', 
        'county_fips_all', 'imprecise', 'military', 'geometry_wkt', 'timezone',
        'state_name', 'state_id', 'county_name', 'City', 'State', 'County'
    ]
    
    # Only drop columns that actually exist
    cols_to_drop = [col for col in cols_to_drop if col in feature_df.columns]
    
    if cols_to_drop:
        feature_df = feature_df.drop(columns=cols_to_drop)
        logger.info(f"Removed {len(cols_to_drop)} irrelevant columns")
    
    return feature_df

def build_features(data, params):
    """
    Main feature building function
    
    Args:
        data (dict): Dictionary of dataframes
        params (dict): Parameters from config
        
    Returns:
        feature_df (pd.DataFrame): Dataframe with all features
    """
    logger.info("Building features")
    
    # Start with zipcodes data instead of looking for 'locations'
    if 'zipcodes' in data and not data['zipcodes'].empty:
        feature_df = data['zipcodes'].copy()
        
        # Basic verification of required columns
        required_cols = ['zipcode', 'latitude', 'longitude']
        missing_cols = [col for col in required_cols if col not in feature_df.columns]
        
        if missing_cols:
            logger.error(f"Missing required columns in zipcodes data: {missing_cols}")
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        logger.info(f"Starting with {len(feature_df)} ZIP codes for feature building")
    else:
        logger.error("No ZIP code data found")
        raise ValueError("ZIP code data is required to build features")
    
    # Apply feature building functions
    try:
        # Build demographic features
        feature_df = build_demographic_features(feature_df, data, params)
        
        # Build competitor features
        feature_df = build_competitor_features(feature_df, data, params)
        
        # Build derived ratio features
        feature_df = build_derived_ratios(feature_df, data, params)
        
        # Build labor and cost features
        feature_df = build_labor_cost_features(feature_df, data, params)
        
        # Check for excessive missing values across features
        missing_pct = feature_df.isna().mean() * 100
        high_missing_features = missing_pct[missing_pct > 50].index.tolist()
        
        if high_missing_features:
            logger.warning(f"Features with >50% missing values: {high_missing_features}")
        
        # Fill any remaining NaN values with median for numeric columns
        numeric_cols = feature_df.select_dtypes(include=np.number).columns
        for col in numeric_cols:
            if feature_df[col].isna().any():
                missing_count = feature_df[col].isna().sum()
                if missing_count > 0:
                    logger.warning(f"Filling {missing_count} missing values in {col} with median")
                    feature_df[col] = feature_df[col].fillna(feature_df[col].median())
    
    except Exception as e:
        logger.error(f"Error building features: {str(e)}")
        logger.exception("Exception details:")
        raise
    
    logger.info(f"Completed feature building with {len(feature_df)} rows and {len(feature_df.columns)} columns")
    logger.info(f"Feature columns: {', '.join(feature_df.columns)}")
    
    return feature_df

def save_features(features, paths):
    """Save engineered features to parquet"""
    output_path = Path(paths["data"]["processed"]) / "features.parquet"
    try:
        features.to_parquet(output_path, index=False)
        logger.info(f"Saved {len(features)} feature records to {output_path}")
    except Exception as e:
        logger.error(f"Error saving features: {e}")
        raise

def main():
    """Main function to run the feature engineering pipeline"""
    logger.info("Starting feature engineering process")
    
    try:
        # Load configuration
        paths, params = load_config()
        logger.info("Configuration loaded successfully")
        
        # Load processed data
        data = load_processed_data(paths)
        logger.info(f"Loaded {len(data)} datasets for feature building")
        
        # Build all features
        features = build_features(data, params)
        
        # Create target variable
        if 'walmart_stores' in data:
            features = create_target_variable(features, data, params)
        else:
            logger.warning("Walmart store data not found, skipping target variable creation")
        
        # Remove irrelevant columns
        features = remove_irrelevant_columns(features)
        
        # Save features
        save_features(features, paths)
        
        logger.info("Feature engineering completed successfully")
        logger.info(f"Final feature dataset shape: {features.shape}")
        return features
        
    except Exception as e:
        logger.error(f"Error in feature engineering process: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main() 