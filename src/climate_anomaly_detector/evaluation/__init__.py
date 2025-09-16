"""Evaluation module for ClimateAnomalyDetector.

This module provides evaluation metrics and benchmarking capabilities.
"""

from .metrics import (
    EvaluationMetric,
    PrecisionMetric,
    RecallMetric,
    F1Metric,
    AUCMetric,
    APMetric,
    FalsePositiveRateMetric,
    DetectionDelayMetric,
    SpatialConsistencyMetric,
    EvaluationResult,
    ModelEvaluator,
    BenchmarkSuite
)

__all__ = [
    'EvaluationMetric',
    'PrecisionMetric',
    'RecallMetric',
    'F1Metric',
    'AUCMetric',
    'APMetric',
    'FalsePositiveRateMetric',
    'DetectionDelayMetric',
    'SpatialConsistencyMetric',
    'EvaluationResult',
    'ModelEvaluator',
    'BenchmarkSuite'
]