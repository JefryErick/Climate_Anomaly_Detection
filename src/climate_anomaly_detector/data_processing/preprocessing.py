"""Data preprocessing module for ClimateAnomalyDetector.

This module provides comprehensive data preprocessing capabilities including
cleaning, normalization, feature engineering, and temporal/spatial transformations.
"""

import pandas as pd
import numpy as np
import xarray as xr
from typing import Dict, List, Optional, Union, Tuple, Any, Callable
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from scipy import stats
from scipy.spatial.distance import cdist
from datetime import datetime, timedelta
import warnings

from ..utils.logger import get_logger, log_operation
from ..utils.config import get_config


class DataCleaner:
    """Data cleaning utilities for climate data."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize data cleaner.
        
        Args:
            config: Configuration dictionary for cleaning parameters.
        """
        self.config = config or {}
        self.logger = get_logger("cad.preprocessing.cleaner")
    
    def remove_outliers(self, data: Union[pd.DataFrame, xr.Dataset], 
                       method: str = 'iqr', 
                       threshold: float = 1.5,
                       variables: Optional[List[str]] = None) -> Union[pd.DataFrame, xr.Dataset]:
        """Remove outliers from data.
        
        Args:
            data: Input data (DataFrame or Dataset).
            method: Outlier detection method ('iqr', 'zscore', 'modified_zscore').
            threshold: Threshold for outlier detection.
            variables: Variables to check for outliers. If None, checks all numeric variables.
            
        Returns:
            Data with outliers removed.
        """
        with log_operation(f"Removing outliers using {method} method", self.logger.name):
            if isinstance(data, pd.DataFrame):
                return self._remove_outliers_dataframe(data, method, threshold, variables)
            elif isinstance(data, xr.Dataset):
                return self._remove_outliers_dataset(data, method, threshold, variables)
            else:
                raise ValueError("Data must be DataFrame or Dataset")
    
    def _remove_outliers_dataframe(self, df: pd.DataFrame, method: str, 
                                  threshold: float, variables: Optional[List[str]]) -> pd.DataFrame:
        """Remove outliers from DataFrame."""
        df_clean = df.copy()
        
        if variables is None:
            variables = df.select_dtypes(include=[np.number]).columns.tolist()
        
        outlier_mask = pd.Series(False, index=df.index)
        
        for var in variables:
            if var not in df.columns:
                continue
            
            if method == 'iqr':
                Q1 = df[var].quantile(0.25)
                Q3 = df[var].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                var_outliers = (df[var] < lower_bound) | (df[var] > upper_bound)
            
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(df[var].dropna()))
                var_outliers = z_scores > threshold
            
            elif method == 'modified_zscore':
                median = df[var].median()
                mad = np.median(np.abs(df[var] - median))
                modified_z_scores = 0.6745 * (df[var] - median) / mad
                var_outliers = np.abs(modified_z_scores) > threshold
            
            else:
                raise ValueError(f"Unknown outlier detection method: {method}")
            
            outlier_mask |= var_outliers
        
        outliers_removed = outlier_mask.sum()
        self.logger.info(f"Removed {outliers_removed} outliers ({outliers_removed/len(df)*100:.2f}%)")
        
        return df_clean[~outlier_mask]
    
    def _remove_outliers_dataset(self, ds: xr.Dataset, method: str, 
                                threshold: float, variables: Optional[List[str]]) -> xr.Dataset:
        """Remove outliers from Dataset."""
        ds_clean = ds.copy()
        
        if variables is None:
            variables = list(ds.data_vars)
        
        for var in variables:
            if var not in ds.data_vars:
                continue
            
            data_array = ds[var]
            
            if method == 'iqr':
                Q1 = data_array.quantile(0.25)
                Q3 = data_array.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outlier_mask = (data_array < lower_bound) | (data_array > upper_bound)
            
            elif method == 'zscore':
                mean = data_array.mean()
                std = data_array.std()
                z_scores = np.abs((data_array - mean) / std)
                outlier_mask = z_scores > threshold
            
            else:
                raise ValueError(f"Method {method} not implemented for Dataset")
            
            # Set outliers to NaN
            ds_clean[var] = data_array.where(~outlier_mask)
            
            outliers_count = outlier_mask.sum().item()
            total_count = data_array.size
            self.logger.info(
                f"Variable {var}: marked {outliers_count} outliers as NaN "
                f"({outliers_count/total_count*100:.2f}%)"
            )
        
        return ds_clean
    
    def handle_missing_values(self, data: Union[pd.DataFrame, xr.Dataset],
                             strategy: str = 'interpolate',
                             **kwargs) -> Union[pd.DataFrame, xr.Dataset]:
        """Handle missing values in data.
        
        Args:
            data: Input data.
            strategy: Strategy for handling missing values 
                     ('drop', 'interpolate', 'forward_fill', 'backward_fill', 'mean', 'knn').
            **kwargs: Additional arguments for the strategy.
            
        Returns:
            Data with missing values handled.
        """
        with log_operation(f"Handling missing values using {strategy}", self.logger.name):
            if isinstance(data, pd.DataFrame):
                return self._handle_missing_dataframe(data, strategy, **kwargs)
            elif isinstance(data, xr.Dataset):
                return self._handle_missing_dataset(data, strategy, **kwargs)
            else:
                raise ValueError("Data must be DataFrame or Dataset")
    
    def _handle_missing_dataframe(self, df: pd.DataFrame, strategy: str, **kwargs) -> pd.DataFrame:
        """Handle missing values in DataFrame."""
        missing_before = df.isnull().sum().sum()
        
        if strategy == 'drop':
            df_clean = df.dropna(**kwargs)
        
        elif strategy == 'interpolate':
            method = kwargs.get('method', 'linear')
            df_clean = df.interpolate(method=method, **kwargs)
        
        elif strategy == 'forward_fill':
            df_clean = df.fillna(method='ffill', **kwargs)
        
        elif strategy == 'backward_fill':
            df_clean = df.fillna(method='bfill', **kwargs)
        
        elif strategy == 'mean':
            df_clean = df.fillna(df.mean(), **kwargs)
        
        elif strategy == 'knn':
            n_neighbors = kwargs.get('n_neighbors', 5)
            imputer = KNNImputer(n_neighbors=n_neighbors)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df_clean = df.copy()
            df_clean[numeric_cols] = imputer.fit_transform(df[numeric_cols])
        
        else:
            raise ValueError(f"Unknown missing value strategy: {strategy}")
        
        missing_after = df_clean.isnull().sum().sum()
        self.logger.info(
            f"Missing values: {missing_before} -> {missing_after} "
            f"({(missing_before-missing_after)/missing_before*100:.1f}% handled)"
        )
        
        return df_clean
    
    def _handle_missing_dataset(self, ds: xr.Dataset, strategy: str, **kwargs) -> xr.Dataset:
        """Handle missing values in Dataset."""
        ds_clean = ds.copy()
        
        for var in ds.data_vars:
            data_array = ds[var]
            missing_before = data_array.isnull().sum().item()
            
            if strategy == 'interpolate':
                method = kwargs.get('method', 'linear')
                dim = kwargs.get('dim', 'time')
                if dim in data_array.dims:
                    ds_clean[var] = data_array.interpolate_na(dim=dim, method=method)
            
            elif strategy == 'forward_fill':
                dim = kwargs.get('dim', 'time')
                if dim in data_array.dims:
                    ds_clean[var] = data_array.fillna(method='ffill', dim=dim)
            
            elif strategy == 'mean':
                ds_clean[var] = data_array.fillna(data_array.mean())
            
            else:
                self.logger.warning(f"Strategy {strategy} not implemented for Dataset")
                continue
            
            missing_after = ds_clean[var].isnull().sum().item()
            self.logger.info(
                f"Variable {var}: {missing_before} -> {missing_after} missing values"
            )
        
        return ds_clean


class DataNormalizer:
    """Data normalization and scaling utilities."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize data normalizer.
        
        Args:
            config: Configuration dictionary for normalization parameters.
        """
        self.config = config or {}
        self.logger = get_logger("cad.preprocessing.normalizer")
        self.scalers: Dict[str, Any] = {}
    
    def normalize_data(self, data: Union[pd.DataFrame, xr.Dataset],
                      method: str = 'standard',
                      variables: Optional[List[str]] = None,
                      fit: bool = True) -> Union[pd.DataFrame, xr.Dataset]:
        """Normalize data using specified method.
        
        Args:
            data: Input data.
            method: Normalization method ('standard', 'minmax', 'robust').
            variables: Variables to normalize. If None, normalizes all numeric variables.
            fit: Whether to fit the scaler or use existing one.
            
        Returns:
            Normalized data.
        """
        with log_operation(f"Normalizing data using {method} method", self.logger.name):
            if isinstance(data, pd.DataFrame):
                return self._normalize_dataframe(data, method, variables, fit)
            elif isinstance(data, xr.Dataset):
                return self._normalize_dataset(data, method, variables, fit)
            else:
                raise ValueError("Data must be DataFrame or Dataset")
    
    def _normalize_dataframe(self, df: pd.DataFrame, method: str, 
                           variables: Optional[List[str]], fit: bool) -> pd.DataFrame:
        """Normalize DataFrame."""
        df_norm = df.copy()
        
        if variables is None:
            variables = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Get or create scaler
        scaler_key = f"{method}_scaler"
        if fit or scaler_key not in self.scalers:
            if method == 'standard':
                scaler = StandardScaler()
            elif method == 'minmax':
                scaler = MinMaxScaler()
            elif method == 'robust':
                scaler = RobustScaler()
            else:
                raise ValueError(f"Unknown normalization method: {method}")
            
            scaler.fit(df[variables])
            self.scalers[scaler_key] = scaler
        else:
            scaler = self.scalers[scaler_key]
        
        # Apply normalization
        df_norm[variables] = scaler.transform(df[variables])
        
        self.logger.info(f"Normalized {len(variables)} variables using {method} scaling")
        return df_norm
    
    def _normalize_dataset(self, ds: xr.Dataset, method: str, 
                         variables: Optional[List[str]], fit: bool) -> xr.Dataset:
        """Normalize Dataset."""
        ds_norm = ds.copy()
        
        if variables is None:
            variables = list(ds.data_vars)
        
        for var in variables:
            if var not in ds.data_vars:
                continue
            
            data_array = ds[var]
            
            if method == 'standard':
                mean = data_array.mean()
                std = data_array.std()
                ds_norm[var] = (data_array - mean) / std
            
            elif method == 'minmax':
                min_val = data_array.min()
                max_val = data_array.max()
                ds_norm[var] = (data_array - min_val) / (max_val - min_val)
            
            elif method == 'robust':
                median = data_array.median()
                q75 = data_array.quantile(0.75)
                q25 = data_array.quantile(0.25)
                iqr = q75 - q25
                ds_norm[var] = (data_array - median) / iqr
            
            else:
                raise ValueError(f"Unknown normalization method: {method}")
        
        self.logger.info(f"Normalized {len(variables)} variables using {method} scaling")
        return ds_norm
    
    def denormalize_data(self, data: Union[pd.DataFrame, xr.Dataset],
                        method: str = 'standard',
                        variables: Optional[List[str]] = None) -> Union[pd.DataFrame, xr.Dataset]:
        """Denormalize data back to original scale.
        
        Args:
            data: Normalized data.
            method: Normalization method used.
            variables: Variables to denormalize.
            
        Returns:
            Denormalized data.
        """
        scaler_key = f"{method}_scaler"
        if scaler_key not in self.scalers:
            raise ValueError(f"No fitted scaler found for method: {method}")
        
        if isinstance(data, pd.DataFrame):
            data_denorm = data.copy()
            if variables is None:
                variables = data.select_dtypes(include=[np.number]).columns.tolist()
            
            scaler = self.scalers[scaler_key]
            data_denorm[variables] = scaler.inverse_transform(data[variables])
            return data_denorm
        
        else:
            raise NotImplementedError("Denormalization for Dataset not implemented")


class FeatureEngineer:
    """Feature engineering utilities for climate data."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize feature engineer.
        
        Args:
            config: Configuration dictionary for feature engineering parameters.
        """
        self.config = config or {}
        self.logger = get_logger("cad.preprocessing.features")
    
    def create_temporal_features(self, data: Union[pd.DataFrame, xr.Dataset],
                               time_column: str = 'time') -> Union[pd.DataFrame, xr.Dataset]:
        """Create temporal features from datetime data.
        
        Args:
            data: Input data with datetime information.
            time_column: Name of the time column/dimension.
            
        Returns:
            Data with additional temporal features.
        """
        with log_operation("Creating temporal features", self.logger.name):
            if isinstance(data, pd.DataFrame):
                return self._create_temporal_features_dataframe(data, time_column)
            elif isinstance(data, xr.Dataset):
                return self._create_temporal_features_dataset(data, time_column)
            else:
                raise ValueError("Data must be DataFrame or Dataset")
    
    def _create_temporal_features_dataframe(self, df: pd.DataFrame, time_column: str) -> pd.DataFrame:
        """Create temporal features for DataFrame."""
        df_features = df.copy()
        
        if time_column not in df.columns:
            if df.index.name == time_column or isinstance(df.index, pd.DatetimeIndex):
                time_series = df.index
            else:
                raise ValueError(f"Time column '{time_column}' not found")
        else:
            # Handle year-only data (convert to datetime)
            if df[time_column].dtype in ['int64', 'int32'] and df[time_column].min() > 1800:
                time_series = pd.to_datetime(df[time_column], format='%Y')
            else:
                time_series = pd.to_datetime(df[time_column])
        
        # Basic temporal features
        df_features['year'] = time_series.dt.year
        df_features['month'] = time_series.dt.month
        df_features['day'] = time_series.dt.day
        df_features['day_of_year'] = time_series.dt.dayofyear
        df_features['week_of_year'] = time_series.dt.isocalendar().week
        df_features['quarter'] = time_series.dt.quarter
        
        # Cyclical features
        df_features['month_sin'] = np.sin(2 * np.pi * time_series.dt.month / 12)
        df_features['month_cos'] = np.cos(2 * np.pi * time_series.dt.month / 12)
        df_features['day_sin'] = np.sin(2 * np.pi * time_series.dt.dayofyear / 365.25)
        df_features['day_cos'] = np.cos(2 * np.pi * time_series.dt.dayofyear / 365.25)
        
        # Season indicators
        df_features['season'] = ((time_series.dt.month % 12 + 3) // 3).map({
            1: 'winter', 2: 'spring', 3: 'summer', 4: 'autumn'
        })
        
        self.logger.info("Created temporal features: year, month, day, cyclical, season")
        return df_features
    
    def _create_temporal_features_dataset(self, ds: xr.Dataset, time_dim: str) -> xr.Dataset:
        """Create temporal features for Dataset."""
        ds_features = ds.copy()
        
        if time_dim not in ds.dims:
            raise ValueError(f"Time dimension '{time_dim}' not found")
        
        time_coord = ds[time_dim]
        
        # Basic temporal features
        ds_features['year'] = (time_dim, time_coord.dt.year.values)
        ds_features['month'] = (time_dim, time_coord.dt.month.values)
        ds_features['day'] = (time_dim, time_coord.dt.day.values)
        ds_features['day_of_year'] = (time_dim, time_coord.dt.dayofyear.values)
        
        # Cyclical features
        ds_features['month_sin'] = (time_dim, np.sin(2 * np.pi * time_coord.dt.month / 12))
        ds_features['month_cos'] = (time_dim, np.cos(2 * np.pi * time_coord.dt.month / 12))
        ds_features['day_sin'] = (time_dim, np.sin(2 * np.pi * time_coord.dt.dayofyear / 365.25))
        ds_features['day_cos'] = (time_dim, np.cos(2 * np.pi * time_coord.dt.dayofyear / 365.25))
        
        self.logger.info("Created temporal features for Dataset")
        return ds_features
    
    def create_spatial_features(self, data: xr.Dataset,
                              lat_dim: str = 'lat',
                              lon_dim: str = 'lon') -> xr.Dataset:
        """Create spatial features from coordinate data.
        
        Args:
            data: Input Dataset with spatial coordinates.
            lat_dim: Name of latitude dimension.
            lon_dim: Name of longitude dimension.
            
        Returns:
            Dataset with additional spatial features.
        """
        with log_operation("Creating spatial features", self.logger.name):
            ds_features = data.copy()
            
            if lat_dim not in ds_features.dims or lon_dim not in ds_features.dims:
                raise ValueError(f"Spatial dimensions '{lat_dim}', '{lon_dim}' not found")
            
            # Get coordinate arrays
            lats = ds_features[lat_dim].values
            lons = ds_features[lon_dim].values
            
            # Create coordinate grids
            lon_grid, lat_grid = np.meshgrid(lons, lats)
            
            # Distance from equator
            ds_features['distance_from_equator'] = ([lat_dim, lon_dim], np.abs(lat_grid))
            
            # Cyclical longitude features
            ds_features['lon_sin'] = ([lat_dim, lon_dim], np.sin(2 * np.pi * lon_grid / 360))
            ds_features['lon_cos'] = ([lat_dim, lon_dim], np.cos(2 * np.pi * lon_grid / 360))
            
            # Cyclical latitude features (for seasonal patterns)
            ds_features['lat_sin'] = ([lat_dim, lon_dim], np.sin(2 * np.pi * lat_grid / 180))
            ds_features['lat_cos'] = ([lat_dim, lon_dim], np.cos(2 * np.pi * lat_grid / 180))
            
            self.logger.info("Created spatial features: distance from equator, cyclical coordinates")
            return ds_features
    
    def create_lagged_features(self, data: Union[pd.DataFrame, xr.Dataset],
                             variables: List[str],
                             lags: List[int],
                             time_dim: str = 'time') -> Union[pd.DataFrame, xr.Dataset]:
        """Create lagged features for time series analysis.
        
        Args:
            data: Input data.
            variables: Variables to create lags for.
            lags: List of lag periods.
            time_dim: Time dimension/column name.
            
        Returns:
            Data with lagged features.
        """
        with log_operation(f"Creating lagged features for {len(variables)} variables", self.logger.name):
            if isinstance(data, pd.DataFrame):
                return self._create_lagged_features_dataframe(data, variables, lags)
            elif isinstance(data, xr.Dataset):
                return self._create_lagged_features_dataset(data, variables, lags, time_dim)
            else:
                raise ValueError("Data must be DataFrame or Dataset")
    
    def _create_lagged_features_dataframe(self, df: pd.DataFrame, 
                                        variables: List[str], lags: List[int]) -> pd.DataFrame:
        """Create lagged features for DataFrame."""
        df_lagged = df.copy()
        
        for var in variables:
            if var not in df.columns:
                continue
            
            for lag in lags:
                lag_col = f"{var}_lag_{lag}"
                df_lagged[lag_col] = df[var].shift(lag)
        
        self.logger.info(f"Created {len(variables) * len(lags)} lagged features")
        return df_lagged
    
    def _create_lagged_features_dataset(self, ds: xr.Dataset, variables: List[str], 
                                      lags: List[int], time_dim: str) -> xr.Dataset:
        """Create lagged features for Dataset."""
        ds_lagged = ds.copy()
        
        for var in variables:
            if var not in ds.data_vars:
                continue
            
            for lag in lags:
                lag_var = f"{var}_lag_{lag}"
                ds_lagged[lag_var] = ds[var].shift({time_dim: lag})
        
        self.logger.info(f"Created {len(variables) * len(lags)} lagged features")
        return ds_lagged


class DataPreprocessor:
    """Main data preprocessing pipeline."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize data preprocessor.
        
        Args:
            config: Configuration dictionary for preprocessing parameters.
        """
        self.config = config or get_config().get('preprocessing', {})
        self.logger = get_logger("cad.preprocessing")
        
        # Initialize components
        self.cleaner = DataCleaner(self.config.get('cleaning', {}))
        self.normalizer = DataNormalizer(self.config.get('normalization', {}))
        self.feature_engineer = FeatureEngineer(self.config.get('feature_engineering', {}))
    
    def preprocess(self, data: Union[pd.DataFrame, xr.Dataset],
                  steps: Optional[List[str]] = None) -> Union[pd.DataFrame, xr.Dataset]:
        """Run complete preprocessing pipeline.
        
        Args:
            data: Input data.
            steps: List of preprocessing steps to run. If None, runs all configured steps.
            
        Returns:
            Preprocessed data.
        """
        if steps is None:
            steps = self.config.get('steps', [
                'clean_outliers', 'handle_missing', 'create_features', 'normalize'
            ])
        
        processed_data = data.copy()
        
        with log_operation("Running preprocessing pipeline", self.logger.name):
            for step in steps:
                if step == 'clean_outliers':
                    outlier_config = self.config.get('outliers', {})
                    processed_data = self.cleaner.remove_outliers(
                        processed_data,
                        method=outlier_config.get('method', 'iqr'),
                        threshold=outlier_config.get('threshold', 1.5)
                    )
                
                elif step == 'handle_missing':
                    missing_config = self.config.get('missing_values', {})
                    processed_data = self.cleaner.handle_missing_values(
                        processed_data,
                        strategy=missing_config.get('strategy', 'interpolate')
                    )
                
                elif step == 'create_features':
                    feature_config = self.config.get('features', {})
                    
                    if feature_config.get('temporal', True):
                        time_column = feature_config.get('time_column', 'TIME_PERIOD')
                        processed_data = self.feature_engineer.create_temporal_features(
                            processed_data, time_column=time_column
                        )
                    
                    if feature_config.get('spatial', True) and isinstance(processed_data, xr.Dataset):
                        processed_data = self.feature_engineer.create_spatial_features(
                            processed_data
                        )
                    
                    if 'lagged' in feature_config:
                        lag_config = feature_config['lagged']
                        processed_data = self.feature_engineer.create_lagged_features(
                            processed_data,
                            variables=lag_config.get('variables', []),
                            lags=lag_config.get('lags', [1, 7, 30])
                        )
                
                elif step == 'normalize':
                    norm_config = self.config.get('normalization', {})
                    processed_data = self.normalizer.normalize_data(
                        processed_data,
                        method=norm_config.get('method', 'standard')
                    )
                
                else:
                    self.logger.warning(f"Unknown preprocessing step: {step}")
        
        self.logger.info("Preprocessing pipeline completed successfully")
        return processed_data


# Convenience functions
def create_preprocessor(config: Optional[Dict[str, Any]] = None) -> DataPreprocessor:
    """Create a data preprocessor.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Configured data preprocessor.
    """
    return DataPreprocessor(config)


def quick_preprocess(data: Union[pd.DataFrame, xr.Dataset],
                    clean_outliers: bool = True,
                    handle_missing: bool = True,
                    normalize: bool = True) -> Union[pd.DataFrame, xr.Dataset]:
    """Quick preprocessing with default settings.
    
    Args:
        data: Input data.
        clean_outliers: Whether to remove outliers.
        handle_missing: Whether to handle missing values.
        normalize: Whether to normalize data.
        
    Returns:
        Preprocessed data.
    """
    preprocessor = DataPreprocessor()
    
    steps = []
    if clean_outliers:
        steps.append('clean_outliers')
    if handle_missing:
        steps.append('handle_missing')
    if normalize:
        steps.append('normalize')
    
    return preprocessor.preprocess(data, steps)