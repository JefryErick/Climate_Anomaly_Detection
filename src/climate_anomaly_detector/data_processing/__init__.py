"""Data processing module for ClimateAnomalyDetector.

This module provides data ingestion, preprocessing, and transformation capabilities.
"""

from .ingestion import (
    DataSource,
    CSVDataSource,
    NetCDFDataSource,
    APIDataSource,
    DataIngestionPipeline
)

from .preprocessing import (
    DataCleaner,
    DataNormalizer,
    FeatureEngineer,
    DataPreprocessor,
    create_preprocessor,
    quick_preprocess
)

__all__ = [
    # Ingestion classes
    'DataSource',
    'CSVDataSource', 
    'NetCDFDataSource',
    'APIDataSource',
    'DataIngestionPipeline',
    
    # Preprocessing classes
    'DataCleaner',
    'DataNormalizer',
    'FeatureEngineer', 
    'DataPreprocessor',
    'create_preprocessor',
    'quick_preprocess'
]