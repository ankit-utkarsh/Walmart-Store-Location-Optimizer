"""
Script to load raw data (CSV/GeoJSON) and convert to parquet format.

This module loads various datasets relevant for Walmart location analysis:
- ZIP code geographical data (uszips.csv)
- Demographic data (wages_population.csv)
- Walmart store locations (Walmart_Store_Locations.csv)
- Target store locations (target_store_locations.csv)
- Real estate data (ZORI_AllHomesPlusMultifamily_SSA.csv)

The script handles proper formatting of ZIP codes as strings with leading zeros
and includes comprehensive logging and error handling.
"""
import pandas as pd
import geopandas as gpd
import yaml
import logging
import os
from pathlib import Path
import numpy as np
import json
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('walmart_ml.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('load_raw')

def load_config():
    """Load configuration from paths.yaml"""
    try:
        with open("configs/paths.yaml", "r") as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        raise

def validate_zipcode(zipcode):
    """Validate and standardize ZIP code format"""
    if pd.isna(zipcode):
        return None
    
    # Convert to string
    zipcode = str(zipcode)
    
    # Remove any non-digit characters
    zipcode = re.sub(r'\D', '', zipcode)
    
    # Check if we have a valid 5-digit ZIP
    if len(zipcode) == 5:
        return zipcode
    elif len(zipcode) > 5:
        # If it's a ZIP+4 format, take the first 5 digits
        return zipcode[:5]
    elif len(zipcode) < 5:
        # Pad with leading zeros
        return zipcode.zfill(5)
    else:
        return None

def load_uszips_data(file_path):
    """Load ZIP code geographical data from uszips.csv"""
    file_path = str(file_path)
    logger.info(f"Loading ZIP code data from {file_path}")
    
    try:
        # Try different encodings
        encodings = ['utf-8', 'latin1', 'cp1252']
        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UnicodeDecodeError(f"Could not decode {file_path} with any of the attempted encodings")
        
        # Standardize column names
        col_mapping = {
            'zip': 'zipcode', 
            'zip_code': 'zipcode', 
            'postal_code': 'zipcode',
            'lat': 'latitude', 
            'long': 'longitude', 
            'lng': 'longitude'
        }
        
        # Rename columns if they exist
        df = df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns})
        
        # Check for required columns after renaming
        required_cols = ['zipcode', 'latitude', 'longitude']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            logger.error(f"Missing required columns in zipcode data: {missing_cols}")
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Standardize ZIP code format
        df['zipcode'] = df['zipcode'].apply(validate_zipcode)
        
        # Remove rows with invalid ZIP codes
        initial_count = len(df)
        df = df.dropna(subset=['zipcode'])
        dropped_count = initial_count - len(df)
        if dropped_count > 0:
            logger.warning(f"Dropped {dropped_count} rows with invalid ZIP codes")
        
        # Add geometry column based on lat/long
        try:
            import shapely.geometry
            df['geometry'] = df.apply(
                lambda row: shapely.geometry.Point(row['longitude'], row['latitude']), 
                axis=1
            )
            # Convert to GeoDataFrame
            df = gpd.GeoDataFrame(df, geometry='geometry')
        except Exception as e:
            logger.warning(f"Could not create geometry column: {e}")
        
        logger.info(f"Successfully loaded {len(df)} ZIP codes")
        return df
    
    except Exception as e:
        logger.error(f"Error loading ZIP code data: {e}")
        raise

def load_wages_population_data(file_path):
    """Load demographic data from wages_population.csv"""
    file_path = str(file_path)
    logger.info(f"Loading demographic data from {file_path}")
    
    try:
        # Try different encodings
        encodings = ['utf-8', 'latin1', 'cp1252']
        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UnicodeDecodeError(f"Could not decode {file_path} with any of the attempted encodings")
        
        # Standardize column names
        col_mapping = {
            'Zipcode': 'zipcode',
            'ZIP': 'zipcode',
            'zip': 'zipcode',
            'zip_code': 'zipcode',
            'EstimatedPopulation': 'population',
            'Population': 'population',
            'TotalWages': 'total_wages',
            'Wages': 'total_wages'
        }
        
        # Rename columns if they exist
        df = df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns})
        
        # Check for required columns
        required_cols = ['zipcode']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            logger.error(f"Missing required columns in demographic data: {missing_cols}")
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Standardize ZIP code format
        df['zipcode'] = df['zipcode'].apply(validate_zipcode)
        
        # Remove rows with invalid ZIP codes
        initial_count = len(df)
        df = df.dropna(subset=['zipcode'])
        dropped_count = initial_count - len(df)
        if dropped_count > 0:
            logger.warning(f"Dropped {dropped_count} rows with invalid ZIP codes")
        
        # Convert numeric columns
        numeric_cols = ['population', 'total_wages', 'TaxReturnsFiled']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Calculate income per capita if both wages and population exist
        if 'total_wages' in df.columns and 'population' in df.columns:
            df['income_per_capita'] = df.apply(
                lambda row: row['total_wages'] / row['population'] if row['population'] > 0 else None, 
                axis=1
            )
        
        logger.info(f"Successfully loaded demographic data for {len(df)} ZIP codes")
        return df
    
    except Exception as e:
        logger.error(f"Error loading demographic data: {e}")
        raise

def load_walmart_stores(file_path):
    """Load Walmart store location data"""
    file_path = str(file_path)
    logger.info(f"Loading Walmart store data from {file_path}")
    
    try:
        # Try different encodings
        encodings = ['utf-8', 'latin1', 'cp1252']
        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UnicodeDecodeError(f"Could not decode {file_path} with any of the attempted encodings")
        
        # Add store type column
        df['store_type'] = 'walmart'
        
        # Standardize column names
        col_mapping = {
            'zip': 'zipcode',
            'zip_code': 'zipcode',
            'postal_code': 'zipcode',
            'lat': 'latitude',
            'long': 'longitude',
            'lng': 'longitude'
        }
        
        # Rename columns if they exist
        df = df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns})
        
        # Check for required columns
        required_cols = ['zipcode']  # Adjust based on your actual data
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            logger.error(f"Missing required columns in Walmart store data: {missing_cols}")
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Standardize ZIP code format
        df['zipcode'] = df['zipcode'].apply(validate_zipcode)
        
        # Remove rows with invalid ZIP codes
        initial_count = len(df)
        df = df.dropna(subset=['zipcode'])
        dropped_count = initial_count - len(df)
        if dropped_count > 0:
            logger.warning(f"Dropped {dropped_count} rows with invalid ZIP codes")
        
        # Create geometry if lat/long are available
        if 'latitude' in df.columns and 'longitude' in df.columns:
            try:
                import shapely.geometry
                df['geometry'] = df.apply(
                    lambda row: shapely.geometry.Point(row['longitude'], row['latitude']) 
                    if not pd.isna(row['latitude']) and not pd.isna(row['longitude']) else None, 
                    axis=1
                )
                # Only convert to GeoDataFrame if we have valid geometries
                if not df['geometry'].isna().all():
                    df = gpd.GeoDataFrame(df, geometry='geometry')
            except Exception as e:
                logger.warning(f"Could not create geometry column: {e}")
        
        logger.info(f"Successfully loaded {len(df)} Walmart stores")
        return df
    
    except Exception as e:
        logger.error(f"Error loading Walmart store data: {e}")
        raise

def load_target_stores(file_path):
    """Load Target store location data"""
    file_path = str(file_path)
    logger.info(f"Loading Target store data from {file_path}")
    
    try:
        # Try different encodings
        encodings = ['utf-8', 'latin1', 'cp1252']
        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UnicodeDecodeError(f"Could not decode {file_path} with any of the attempted encodings")
        
        # Add store type column
        df['store_type'] = 'target'
        
        # This CSV has a specific format with columns like Address.PostalCode, Address.Latitude, etc.
        # Create a mapping of the specific column names to our standardized names
        col_mapping = {
            'Address.PostalCode': 'zipcode',
            'Address.Latitude': 'latitude',
            'Address.Longitude': 'longitude',
            'Address.City': 'city',
            'Address.Subdivision': 'state',
            'Address.FormattedAddress': 'address',
            'Name': 'name',
            'PhoneNumber': 'phone_number',
            'ID': 'store_id'
        }
        
        # Rename columns if they exist
        df = df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns})
        
        # Handle case where zipcode might include additional parts (e.g., 12345-6789)
        if 'zipcode' in df.columns:
            # Extract just the first part of the ZIP code
            df['zipcode'] = df['zipcode'].str.extract(r'(\d{5})', expand=False)
        
        # Check for required columns
        required_cols = ['zipcode']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            logger.error(f"Missing required columns in Target store data after renaming: {missing_cols}")
            logger.info(f"Available columns are: {list(df.columns)}")
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Standardize ZIP code format
        df['zipcode'] = df['zipcode'].apply(validate_zipcode)
        
        # Remove rows with invalid ZIP codes
        initial_count = len(df)
        df = df.dropna(subset=['zipcode'])
        dropped_count = initial_count - len(df)
        if dropped_count > 0:
            logger.warning(f"Dropped {dropped_count} rows with invalid ZIP codes")
        
        # Create geometry if lat/long are available
        if 'latitude' in df.columns and 'longitude' in df.columns:
            try:
                import shapely.geometry
                df['geometry'] = df.apply(
                    lambda row: shapely.geometry.Point(row['longitude'], row['latitude']) 
                    if not pd.isna(row['latitude']) and not pd.isna(row['longitude']) else None, 
                    axis=1
                )
                # Only convert to GeoDataFrame if we have valid geometries
                if not df['geometry'].isna().all():
                    df = gpd.GeoDataFrame(df, geometry='geometry')
            except Exception as e:
                logger.warning(f"Could not create geometry column: {e}")
        
        logger.info(f"Successfully loaded {len(df)} Target stores")
        return df
    
    except Exception as e:
        logger.error(f"Error loading Target store data: {e}")
        raise

def load_real_estate_data(file_path):
    """Load real estate data from ZORI CSV"""
    file_path = str(file_path)
    logger.info(f"Loading real estate data from {file_path}")
    
    try:
        # Try different encodings
        encodings = ['utf-8', 'latin1', 'cp1252']
        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UnicodeDecodeError(f"Could not decode {file_path} with any of the attempted encodings")
        
        # This file likely has dates as columns and ZIP codes as rows
        # We need to melt it to have a more usable format
        
        # Check if we have a RegionName column or similar that contains ZIP codes
        zipcode_cols = [col for col in df.columns if col.lower() in ['regionname', 'region', 'zip', 'zipcode', 'postalcode']]
        
        if not zipcode_cols:
            logger.error("Could not find ZIP code column in real estate data")
            raise ValueError("Could not find ZIP code column in real estate data")
        
        zipcode_col = zipcode_cols[0]
        
        # Identify date columns - they should be the numeric columns except for any ID/region columns
        id_cols = [col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col]) or
                  col.lower() in ['regionid', 'sizeid', 'regionname', 'region', 'zip', 'zipcode']]
        date_cols = [col for col in df.columns if col not in id_cols]
        
        if date_cols:
            # Melt the dataframe to convert from wide to long format
            melted_df = pd.melt(
                df,
                id_vars=id_cols,
                value_vars=date_cols,
                var_name='date',
                value_name='price'
            )
            
            # Convert date column if needed
            try:
                melted_df['date'] = pd.to_datetime(melted_df['date'])
            except:
                logger.warning("Could not convert date column to datetime format")
            
            # Rename ZIP code column to 'zipcode'
            melted_df = melted_df.rename(columns={zipcode_col: 'zipcode'})
            
        else:
            # If no date columns found, just rename the zipcode column
            melted_df = df.rename(columns={zipcode_col: 'zipcode'})
        
        # Standardize ZIP code format
        melted_df['zipcode'] = melted_df['zipcode'].apply(validate_zipcode)
        
        # Remove rows with invalid ZIP codes
        initial_count = len(melted_df)
        melted_df = melted_df.dropna(subset=['zipcode'])
        dropped_count = initial_count - len(melted_df)
        if dropped_count > 0:
            logger.warning(f"Dropped {dropped_count} rows with invalid ZIP codes")
        
        # Convert price to numeric
        if 'price' in melted_df.columns:
            melted_df['price'] = pd.to_numeric(melted_df['price'], errors='coerce')
        
        logger.info(f"Successfully loaded real estate data with {len(melted_df)} records for {melted_df['zipcode'].nunique()} ZIP codes")
        return melted_df
    
    except Exception as e:
        logger.error(f"Error loading real estate data: {e}")
        raise

def load_data(config):
    """Load all raw data from specified paths"""
    raw_dir = Path(config['data']['raw'])
    data = {}
    
    # Check if raw directory exists
    if not raw_dir.exists():
        logger.error(f"Raw data directory does not exist: {raw_dir}")
        raise FileNotFoundError(f"Directory not found: {raw_dir}")
    
    # Define file paths for the specific datasets
    uszips_path = raw_dir / "uszips.csv"
    wages_population_path = raw_dir / "wages_population.csv"
    walmart_stores_path = raw_dir / "Walmart_Store_Locations.csv"
    target_stores_path = raw_dir / "target_store_locations.csv"
    real_estate_path = raw_dir / "ZORI_AllHomesPlusMultifamily_SSA.csv"
    
    # Load each dataset if the file exists
    # 1. ZIP code data
    if uszips_path.exists():
        try:
            data['zipcodes'] = load_uszips_data(uszips_path)
            logger.info(f"Loaded ZIP code data from {uszips_path}")
        except Exception as e:
            logger.error(f"Failed to load ZIP code data: {e}")
    else:
        logger.warning(f"ZIP code data file not found: {uszips_path}")
    
    # 2. Demographic/wages data
    if wages_population_path.exists():
        try:
            data['demographics'] = load_wages_population_data(wages_population_path)
            logger.info(f"Loaded demographic data from {wages_population_path}")
        except Exception as e:
            logger.error(f"Failed to load demographic data: {e}")
    else:
        logger.warning(f"Demographic data file not found: {wages_population_path}")
    
    # 3. Walmart store data
    if walmart_stores_path.exists():
        try:
            data['walmart_stores'] = load_walmart_stores(walmart_stores_path)
            logger.info(f"Loaded Walmart store data from {walmart_stores_path}")
        except Exception as e:
            logger.error(f"Failed to load Walmart store data: {e}")
    else:
        logger.warning(f"Walmart store data file not found: {walmart_stores_path}")
    
    # 4. Target store data
    if target_stores_path.exists():
        try:
            data['target_stores'] = load_target_stores(target_stores_path)
            logger.info(f"Loaded Target store data from {target_stores_path}")
        except Exception as e:
            logger.error(f"Failed to load Target store data: {e}")
    else:
        logger.warning(f"Target store data file not found: {target_stores_path}")
    
    # 5. Real estate data
    if real_estate_path.exists():
        try:
            data['real_estate'] = load_real_estate_data(real_estate_path)
            logger.info(f"Loaded real estate data from {real_estate_path}")
        except Exception as e:
            logger.error(f"Failed to load real estate data: {e}")
    else:
        logger.warning(f"Real estate data file not found: {real_estate_path}")
    
    # Check if we loaded any data
    if not data:
        logger.error("No data files were loaded")
        raise FileNotFoundError("No data files were found or loaded")
    
    return data

def save_parquet(data, config):
    """Save data to parquet format"""
    processed_dir = Path(config['data']['processed'])
    processed_dir.mkdir(exist_ok=True, parents=True)
    
    # Save each dataframe in the data dictionary
    for name, df in data.items():
        if df is not None and not df.empty:
            # If this is a GeoDataFrame, convert geometry to WKT string
            if isinstance(df, gpd.GeoDataFrame) and 'geometry' in df.columns:
                # Create a copy to avoid modifying the original
                df_to_save = df.copy()
                if not df_to_save['geometry'].isna().all():
                    df_to_save['geometry_wkt'] = df_to_save['geometry'].apply(lambda geom: geom.wkt if geom else None)
                    df_to_save = df_to_save.drop(columns=['geometry'])
                else:
                    df_to_save = df_to_save.drop(columns=['geometry'])
            else:
                df_to_save = df
            
            output_path = processed_dir / f"{name}.parquet"
            try:
                df_to_save.to_parquet(output_path, index=False)
                logger.info(f"Saved {len(df_to_save)} records to {output_path}")
            except Exception as e:
                logger.error(f"Error saving to {output_path}: {e}")
        else:
            logger.warning(f"Skipping empty dataframe: {name}")

def main():
    """Main function to load and process all data"""
    logger.info("Starting data loading process")
    
    try:
        # Load configuration
        config = load_config()
        logger.info("Configuration loaded successfully")
        
        # Load all data
        data = load_data(config)
        
        # Log summary of loaded data
        for name, df in data.items():
            logger.info(f"Loaded {name}: {len(df)} records with columns {list(df.columns)}")
        
        # Save as parquet files
        save_parquet(data, config)
        
        logger.info("Data loading and processing completed successfully")
        return data
        
    except Exception as e:
        logger.error(f"Error in data loading process: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main() 