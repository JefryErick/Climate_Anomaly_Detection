"""ClimateAnomalyDetector (CAD) Framework

A scalable machine learning framework for real-time climate anomaly detection
using multi-decadal ERA5 data.

This package provides:
- Hybrid anomaly detection combining spatial and temporal approaches
- Distributed processing capabilities for massive climate datasets
- Real-time streaming and alert systems
- Comprehensive evaluation and benchmarking tools

Author: Climate Research Team
Version: 1.0.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Climate Research Team"
__email__ = "research@climate-detector.org"
__license__ = "MIT"

# Core imports
from .data_processing import DataIngestionPipeline, FeatureEngineer
from .models import HybridAnomalyDetector, SpatialAnomalyDetector, TemporalAnomalyDetector
from .distributed import SparkClimateProcessor, StreamingAnomalyDetector
from .evaluation import ModelEvaluator, BenchmarkSuite
from .alerts import AlertSystem, AlertVisualizer
from .utils import Config, Logger

__all__ = [
    "DataIngestionPipeline",
    "FeatureEngineer", 
    "HybridAnomalyDetector",
    "SpatialAnomalyDetector",
    "TemporalAnomalyDetector",
    "SparkClimateProcessor",
    "StreamingAnomalyDetector",
    "ModelEvaluator",
    "BenchmarkSuite",
    "AlertSystem",
    "AlertVisualizer",
    "Config",
    "Logger"
]