"""Data ingestion module for ClimateAnomalyDetector.

This module handles data ingestion from various sources including
CSV files, NetCDF files, APIs, and streaming data sources.
"""

import pandas as pd
import numpy as np
import xarray as xr
from pathlib import Path
from typing import Dict, List, Optional, Union, Iterator, Any
from abc import ABC, abstractmethod
import requests
import json
from datetime import datetime, timedelta

from ..utils.logger import get_logger, log_operation
from ..utils.config import get_config


class DataSource(ABC):
    """Abstract base class for data sources."""
    
    def __init__(self, source_id: str, config: Dict[str, Any]):
        """Initialize data source.
        
        Args:
            source_id: Unique identifier for the data source.
            config: Configuration dictionary for the source.
        """
        self.source_id = source_id
        self.config = config
        self.logger = get_logger(f"cad.ingestion.{source_id}")
    
    @abstractmethod
    def read_data(self, **kwargs) -> Union[pd.DataFrame, xr.Dataset]:
        """Read data from the source.
        
        Returns:
            Data as DataFrame or Dataset.
        """
        pass
    
    @abstractmethod
    def validate_data(self, data: Union[pd.DataFrame, xr.Dataset]) -> bool:
        """Validate the ingested data.
        
        Args:
            data: Data to validate.
            
        Returns:
            True if data is valid, False otherwise.
        """
        pass


class CSVDataSource(DataSource):
    """CSV file data source."""
    
    def read_data(self, file_path: Optional[str] = None, **kwargs) -> pd.DataFrame:
        """Read data from CSV file.
        
        Args:
            file_path: Path to CSV file. If None, uses config.
            **kwargs: Additional arguments for pd.read_csv.
            
        Returns:
            DataFrame with the CSV data.
        """
        file_path = file_path or self.config.get('file_path')
        if not file_path:
            raise ValueError("No file path specified")
        
        with log_operation(f"Reading CSV: {file_path}", self.logger.name):
            # Default CSV reading parameters
            csv_params = {
                'parse_dates': self.config.get('parse_dates', True),
                'index_col': self.config.get('index_col'),
                'encoding': self.config.get('encoding', 'utf-8'),
                **kwargs
            }
            
            data = pd.read_csv(file_path, **csv_params)
            
            # Apply column mapping if specified
            column_mapping = self.config.get('column_mapping', {})
            if column_mapping:
                data = data.rename(columns=column_mapping)
            
            self.logger.info(f"Loaded {len(data)} records from {file_path}")
            return data
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """Validate CSV data.
        
        Args:
            data: DataFrame to validate.
            
        Returns:
            True if valid, False otherwise.
        """
        required_columns = self.config.get('required_columns', [])
        
        # Check required columns
        missing_columns = set(required_columns) - set(data.columns)
        if missing_columns:
            self.logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for empty data
        if data.empty:
            self.logger.error("Data is empty")
            return False
        
        # Check data types
        expected_dtypes = self.config.get('expected_dtypes', {})
        for col, expected_dtype in expected_dtypes.items():
            if col in data.columns:
                if not pd.api.types.is_dtype_equal(data[col].dtype, expected_dtype):
                    self.logger.warning(
                        f"Column {col} has dtype {data[col].dtype}, "
                        f"expected {expected_dtype}"
                    )
        
        return True


class NetCDFDataSource(DataSource):
    """NetCDF file data source for climate data."""
    
    def read_data(self, file_path: Optional[str] = None, **kwargs) -> xr.Dataset:
        """Read data from NetCDF file.
        
        Args:
            file_path: Path to NetCDF file. If None, uses config.
            **kwargs: Additional arguments for xr.open_dataset.
            
        Returns:
            xarray Dataset with the NetCDF data.
        """
        file_path = file_path or self.config.get('file_path')
        if not file_path:
            raise ValueError("No file path specified")
        
        with log_operation(f"Reading NetCDF: {file_path}", self.logger.name):
            # Default NetCDF reading parameters
            netcdf_params = {
                'chunks': self.config.get('chunks', 'auto'),
                'decode_times': self.config.get('decode_times', True),
                **kwargs
            }
            
            dataset = xr.open_dataset(file_path, **netcdf_params)
            
            # Select specific variables if specified
            variables = self.config.get('variables')
            if variables:
                dataset = dataset[variables]
            
            # Select time range if specified
            time_range = self.config.get('time_range')
            if time_range and 'time' in dataset.dims:
                start_time, end_time = time_range
                dataset = dataset.sel(time=slice(start_time, end_time))
            
            self.logger.info(f"Loaded NetCDF dataset with shape: {dataset.dims}")
            return dataset
    
    def validate_data(self, data: xr.Dataset) -> bool:
        """Validate NetCDF data.
        
        Args:
            data: Dataset to validate.
            
        Returns:
            True if valid, False otherwise.
        """
        required_variables = self.config.get('required_variables', [])
        
        # Check required variables
        missing_variables = set(required_variables) - set(data.data_vars)
        if missing_variables:
            self.logger.error(f"Missing required variables: {missing_variables}")
            return False
        
        # Check dimensions
        required_dims = self.config.get('required_dimensions', [])
        missing_dims = set(required_dims) - set(data.dims)
        if missing_dims:
            self.logger.error(f"Missing required dimensions: {missing_dims}")
            return False
        
        # Check for NaN values
        for var in data.data_vars:
            nan_count = data[var].isnull().sum().item()
            if nan_count > 0:
                self.logger.warning(f"Variable {var} has {nan_count} NaN values")
        
        return True


class APIDataSource(DataSource):
    """API data source for real-time climate data."""
    
    def read_data(self, endpoint: Optional[str] = None, **kwargs) -> pd.DataFrame:
        """Read data from API endpoint.
        
        Args:
            endpoint: API endpoint URL. If None, uses config.
            **kwargs: Additional parameters for the API request.
            
        Returns:
            DataFrame with the API data.
        """
        endpoint = endpoint or self.config.get('endpoint')
        if not endpoint:
            raise ValueError("No API endpoint specified")
        
        with log_operation(f"Fetching data from API: {endpoint}", self.logger.name):
            # Prepare request parameters
            params = self.config.get('params', {})
            params.update(kwargs)
            
            headers = self.config.get('headers', {})
            timeout = self.config.get('timeout', 30)
            
            # Make API request
            response = requests.get(
                endpoint, 
                params=params, 
                headers=headers, 
                timeout=timeout
            )
            response.raise_for_status()
            
            # Parse response
            data_format = self.config.get('format', 'json')
            if data_format == 'json':
                json_data = response.json()
                
                # Extract data from nested structure if needed
                data_path = self.config.get('data_path', [])
                for key in data_path:
                    json_data = json_data[key]
                
                data = pd.DataFrame(json_data)
            else:
                raise ValueError(f"Unsupported data format: {data_format}")
            
            # Apply transformations
            transformations = self.config.get('transformations', {})
            for column, transformation in transformations.items():
                if column in data.columns:
                    if transformation == 'datetime':
                        data[column] = pd.to_datetime(data[column])
                    elif transformation == 'numeric':
                        data[column] = pd.to_numeric(data[column], errors='coerce')
            
            self.logger.info(f"Fetched {len(data)} records from API")
            return data
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """Validate API data.
        
        Args:
            data: DataFrame to validate.
            
        Returns:
            True if valid, False otherwise.
        """
        # Check for empty response
        if data.empty:
            self.logger.error("API returned empty data")
            return False
        
        # Check required fields
        required_fields = self.config.get('required_fields', [])
        missing_fields = set(required_fields) - set(data.columns)
        if missing_fields:
            self.logger.error(f"Missing required fields: {missing_fields}")
            return False
        
        # Check data freshness
        max_age_hours = self.config.get('max_age_hours')
        if max_age_hours and 'timestamp' in data.columns:
            latest_timestamp = pd.to_datetime(data['timestamp']).max()
            age_hours = (datetime.now() - latest_timestamp).total_seconds() / 3600
            
            if age_hours > max_age_hours:
                self.logger.warning(
                    f"Data is {age_hours:.1f} hours old, "
                    f"maximum age is {max_age_hours} hours"
                )
        
        return True


class DataIngestionPipeline:
    """Main data ingestion pipeline."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize ingestion pipeline.
        
        Args:
            config_path: Path to configuration file.
        """
        self.config = get_config()
        self.logger = get_logger("cad.ingestion")
        self.sources: Dict[str, DataSource] = {}
        
        # Initialize data sources from config
        self._initialize_sources()
    
    def _initialize_sources(self) -> None:
        """Initialize data sources from configuration."""
        sources_config = self.config.get('data.sources', {})
        
        for source_id, source_config in sources_config.items():
            source_type = source_config.get('type')
            
            if source_type == 'csv':
                self.sources[source_id] = CSVDataSource(source_id, source_config)
            elif source_type == 'netcdf':
                self.sources[source_id] = NetCDFDataSource(source_id, source_config)
            elif source_type == 'api':
                self.sources[source_id] = APIDataSource(source_id, source_config)
            else:
                self.logger.warning(f"Unknown source type: {source_type}")
    
    def ingest_data(self, source_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Ingest data from specified sources.
        
        Args:
            source_ids: List of source IDs to ingest. If None, ingests all.
            
        Returns:
            Dictionary mapping source IDs to ingested data.
        """
        if source_ids is None:
            source_ids = list(self.sources.keys())
        
        ingested_data = {}
        
        for source_id in source_ids:
            if source_id not in self.sources:
                self.logger.error(f"Unknown source ID: {source_id}")
                continue
            
            try:
                with log_operation(f"Ingesting from {source_id}", self.logger.name):
                    source = self.sources[source_id]
                    data = source.read_data()
                    
                    if source.validate_data(data):
                        ingested_data[source_id] = data
                        self.logger.info(f"Successfully ingested data from {source_id}")
                    else:
                        self.logger.error(f"Data validation failed for {source_id}")
            
            except Exception as e:
                self.logger.error(f"Failed to ingest data from {source_id}: {e}")
        
        return ingested_data
    
    def get_source_info(self, source_id: str) -> Dict[str, Any]:
        """Get information about a data source.
        
        Args:
            source_id: Source identifier.
            
        Returns:
            Dictionary with source information.
        """
        if source_id not in self.sources:
            raise ValueError(f"Unknown source ID: {source_id}")
        
        source = self.sources[source_id]
        return {
            'source_id': source_id,
            'type': type(source).__name__,
            'config': source.config
        }
    
    def list_sources(self) -> List[str]:
        """List available data sources.
        
        Returns:
            List of source IDs.
        """
        return list(self.sources.keys())


# Convenience functions
def create_ingestion_pipeline(config_path: Optional[str] = None) -> DataIngestionPipeline:
    """Create a data ingestion pipeline.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configured ingestion pipeline.
    """
    return DataIngestionPipeline(config_path)


def ingest_csv(file_path: str, **kwargs) -> pd.DataFrame:
    """Quick function to ingest CSV data.
    
    Args:
        file_path: Path to CSV file.
        **kwargs: Additional arguments for pd.read_csv.
        
    Returns:
        DataFrame with CSV data.
    """
    source = CSVDataSource('temp', {'file_path': file_path})
    return source.read_data(**kwargs)


def ingest_netcdf(file_path: str, **kwargs) -> xr.Dataset:
    """Quick function to ingest NetCDF data.
    
    Args:
        file_path: Path to NetCDF file.
        **kwargs: Additional arguments for xr.open_dataset.
        
    Returns:
        xarray Dataset with NetCDF data.
    """
    source = NetCDFDataSource('temp', {'file_path': file_path})
    return source.read_data(**kwargs)