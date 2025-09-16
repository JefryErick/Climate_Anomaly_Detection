"""Distributed processing module for ClimateAnomalyDetector.

This module provides distributed computing and streaming capabilities.
"""

from .spark_processor import (
    SparkClimateProcessor,
    DistributedAnomalyDetector
)

from .streaming import (
    ClimateDataPoint,
    AnomalyResult,
    StreamingDataSource,
    KafkaDataSource,
    SimulatedDataSource,
    StreamingAnomalyDetector,
    KafkaDataProducer
)

__all__ = [
    # Spark processing
    'SparkClimateProcessor',
    'DistributedAnomalyDetector',
    
    # Streaming
    'ClimateDataPoint',
    'AnomalyResult',
    'StreamingDataSource',
    'KafkaDataSource',
    'SimulatedDataSource',
    'StreamingAnomalyDetector',
    'KafkaDataProducer'
]