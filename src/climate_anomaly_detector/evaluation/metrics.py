"""Evaluation metrics and benchmarking for ClimateAnomalyDetector.

This module provides comprehensive evaluation capabilities including
performance metrics, validation, and benchmarking for anomaly detection models.
"""

import numpy as np
import pandas as pd
import xarray as xr
from typing import Dict, List, Optional, Union, Any, Tuple, Callable
from abc import ABC, abstractmethod
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
from pathlib import Path
import json

from ..utils.logger import get_logger, log_operation
from ..utils.config import get_config


class EvaluationMetric(ABC):
    """Abstract base class for evaluation metrics."""
    
    def __init__(self, name: str, higher_is_better: bool = True):
        """Initialize metric.
        
        Args:
            name: Metric name.
            higher_is_better: Whether higher values indicate better performance.
        """
        self.name = name
        self.higher_is_better = higher_is_better
    
    @abstractmethod
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray, 
               y_scores: Optional[np.ndarray] = None) -> float:
        """Compute metric value.
        
        Args:
            y_true: True binary labels.
            y_pred: Predicted binary labels.
            y_scores: Prediction scores/probabilities.
            
        Returns:
            Metric value.
        """
        pass
    
    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray,
                y_scores: Optional[np.ndarray] = None) -> float:
        """Compute metric (callable interface)."""
        return self.compute(y_true, y_pred, y_scores)


class PrecisionMetric(EvaluationMetric):
    """Precision metric."""
    
    def __init__(self, average: str = 'binary'):
        super().__init__("Precision", higher_is_better=True)
        self.average = average
    
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray,
               y_scores: Optional[np.ndarray] = None) -> float:
        """Compute precision."""
        return precision_score(y_true, y_pred, average=self.average, zero_division=0)


class RecallMetric(EvaluationMetric):
    """Recall metric."""
    
    def __init__(self, average: str = 'binary'):
        super().__init__("Recall", higher_is_better=True)
        self.average = average
    
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray,
               y_scores: Optional[np.ndarray] = None) -> float:
        """Compute recall."""
        return recall_score(y_true, y_pred, average=self.average, zero_division=0)


class F1Metric(EvaluationMetric):
    """F1-score metric."""
    
    def __init__(self, average: str = 'binary'):
        super().__init__("F1-Score", higher_is_better=True)
        self.average = average
    
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray,
               y_scores: Optional[np.ndarray] = None) -> float:
        """Compute F1-score."""
        return f1_score(y_true, y_pred, average=self.average, zero_division=0)


class AUCMetric(EvaluationMetric):
    """Area Under ROC Curve metric."""
    
    def __init__(self):
        super().__init__("AUC-ROC", higher_is_better=True)
    
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray,
               y_scores: Optional[np.ndarray] = None) -> float:
        """Compute AUC-ROC."""
        if y_scores is None:
            y_scores = y_pred.astype(float)
        
        try:
            return roc_auc_score(y_true, y_scores)
        except ValueError:
            # Handle case where only one class is present
            return 0.5


class APMetric(EvaluationMetric):
    """Average Precision metric."""
    
    def __init__(self):
        super().__init__("Average Precision", higher_is_better=True)
    
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray,
               y_scores: Optional[np.ndarray] = None) -> float:
        """Compute Average Precision."""
        if y_scores is None:
            y_scores = y_pred.astype(float)
        
        try:
            return average_precision_score(y_true, y_scores)
        except ValueError:
            return 0.0


class FalsePositiveRateMetric(EvaluationMetric):
    """False Positive Rate metric."""
    
    def __init__(self):
        super().__init__("False Positive Rate", higher_is_better=False)
    
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray,
               y_scores: Optional[np.ndarray] = None) -> float:
        """Compute False Positive Rate."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return fp / (fp + tn) if (fp + tn) > 0 else 0.0


class DetectionDelayMetric(EvaluationMetric):
    """Detection delay metric for time series anomalies."""
    
    def __init__(self):
        super().__init__("Detection Delay", higher_is_better=False)
    
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray,
               y_scores: Optional[np.ndarray] = None) -> float:
        """Compute average detection delay.
        
        Args:
            y_true: True anomaly labels (time series).
            y_pred: Predicted anomaly labels (time series).
            y_scores: Not used for this metric.
            
        Returns:
            Average detection delay in time steps.
        """
        delays = []
        
        # Find anomaly segments in ground truth
        anomaly_starts = []
        in_anomaly = False
        
        for i, label in enumerate(y_true):
            if label == 1 and not in_anomaly:
                anomaly_starts.append(i)
                in_anomaly = True
            elif label == 0 and in_anomaly:
                in_anomaly = False
        
        # Calculate detection delay for each anomaly
        for start_idx in anomaly_starts:
            # Find first detection after anomaly start
            detection_idx = None
            for i in range(start_idx, len(y_pred)):
                if y_pred[i] == 1:
                    detection_idx = i
                    break
            
            if detection_idx is not None:
                delays.append(detection_idx - start_idx)
            else:
                # Anomaly not detected - use maximum possible delay
                delays.append(len(y_pred) - start_idx)
        
        return np.mean(delays) if delays else 0.0


class SpatialConsistencyMetric(EvaluationMetric):
    """Spatial consistency metric for spatial anomaly detection."""
    
    def __init__(self, distance_threshold: float = 1.0):
        super().__init__("Spatial Consistency", higher_is_better=True)
        self.distance_threshold = distance_threshold
    
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray,
               coordinates: Optional[np.ndarray] = None) -> float:
        """Compute spatial consistency.
        
        Args:
            y_true: True anomaly labels.
            y_pred: Predicted anomaly labels.
            coordinates: Spatial coordinates (lat, lon) for each point.
            
        Returns:
            Spatial consistency score.
        """
        if coordinates is None:
            # If no coordinates provided, return standard accuracy
            return np.mean(y_true == y_pred)
        
        # Calculate spatial consistency based on neighboring predictions
        consistency_scores = []
        
        for i, (true_label, pred_label) in enumerate(zip(y_true, y_pred)):
            if pred_label == 1:  # Only check consistency for predicted anomalies
                # Find neighbors within distance threshold
                distances = np.sqrt(np.sum((coordinates - coordinates[i])**2, axis=1))
                neighbors = np.where((distances <= self.distance_threshold) & (distances > 0))[0]
                
                if len(neighbors) > 0:
                    # Check if neighbors also have anomalies (spatial consistency)
                    neighbor_predictions = y_pred[neighbors]
                    consistency = np.mean(neighbor_predictions)
                    consistency_scores.append(consistency)
        
        return np.mean(consistency_scores) if consistency_scores else 0.0


class EvaluationResult:
    """Container for evaluation results."""
    
    def __init__(self, model_name: str, dataset_name: str):
        """Initialize evaluation result.
        
        Args:
            model_name: Name of the evaluated model.
            dataset_name: Name of the dataset used.
        """
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.timestamp = datetime.now()
        self.metrics: Dict[str, float] = {}
        self.confusion_matrix: Optional[np.ndarray] = None
        self.classification_report: Optional[str] = None
        self.metadata: Dict[str, Any] = {}
    
    def add_metric(self, name: str, value: float) -> None:
        """Add a metric to the results.
        
        Args:
            name: Metric name.
            value: Metric value.
        """
        self.metrics[name] = value
    
    def add_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Add confusion matrix.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
        """
        self.confusion_matrix = confusion_matrix(y_true, y_pred)
        self.classification_report = classification_report(y_true, y_pred)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary.
        
        Returns:
            Dictionary representation.
        """
        result = {
            'model_name': self.model_name,
            'dataset_name': self.dataset_name,
            'timestamp': self.timestamp.isoformat(),
            'metrics': self.metrics,
            'metadata': self.metadata
        }
        
        if self.confusion_matrix is not None:
            result['confusion_matrix'] = self.confusion_matrix.tolist()
        
        if self.classification_report is not None:
            result['classification_report'] = self.classification_report
        
        return result
    
    def save(self, filepath: str) -> None:
        """Save results to file.
        
        Args:
            filepath: Output file path.
        """
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'EvaluationResult':
        """Load results from file.
        
        Args:
            filepath: Input file path.
            
        Returns:
            Loaded evaluation result.
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        result = cls(data['model_name'], data['dataset_name'])
        result.timestamp = datetime.fromisoformat(data['timestamp'])
        result.metrics = data['metrics']
        result.metadata = data.get('metadata', {})
        
        if 'confusion_matrix' in data:
            result.confusion_matrix = np.array(data['confusion_matrix'])
        
        if 'classification_report' in data:
            result.classification_report = data['classification_report']
        
        return result


class ModelEvaluator:
    """Comprehensive model evaluation system."""
    
    def __init__(self, metrics: Optional[List[EvaluationMetric]] = None,
                 config: Optional[Dict[str, Any]] = None):
        """Initialize evaluator.
        
        Args:
            metrics: List of evaluation metrics to use.
            config: Configuration dictionary.
        """
        self.config = config or get_config().get('evaluation', {})
        self.logger = get_logger("cad.evaluation")
        
        # Initialize default metrics if none provided
        if metrics is None:
            self.metrics = [
                PrecisionMetric(),
                RecallMetric(),
                F1Metric(),
                AUCMetric(),
                APMetric(),
                FalsePositiveRateMetric(),
                DetectionDelayMetric()
            ]
        else:
            self.metrics = metrics
        
        # Results storage
        self.results: List[EvaluationResult] = []
    
    def evaluate_model(self, model: Any, X_test: Union[np.ndarray, pd.DataFrame, xr.Dataset],
                      y_test: np.ndarray, model_name: str,
                      dataset_name: str = "test") -> EvaluationResult:
        """Evaluate a single model.
        
        Args:
            model: Trained model with predict method.
            X_test: Test features.
            y_test: Test labels.
            model_name: Name of the model.
            dataset_name: Name of the dataset.
            
        Returns:
            Evaluation results.
        """
        with log_operation(f"Evaluating model {model_name}", self.logger.name):
            result = EvaluationResult(model_name, dataset_name)
            
            # Get predictions
            if hasattr(model, 'predict'):
                y_pred = model.predict(X_test)
            else:
                raise ValueError(f"Model {model_name} does not have a predict method")
            
            # Get prediction scores if available
            y_scores = None
            if hasattr(model, 'predict_proba'):
                y_scores = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, 'decision_function'):
                y_scores = model.decision_function(X_test)
            elif hasattr(model, 'score_samples'):
                y_scores = model.score_samples(X_test)
            
            # Ensure binary predictions
            if len(np.unique(y_pred)) > 2:
                # Convert to binary (anomaly vs normal)
                threshold = np.percentile(y_pred, 95)  # Top 5% as anomalies
                y_pred_binary = (y_pred > threshold).astype(int)
            else:
                y_pred_binary = y_pred.astype(int)
            
            # Compute metrics
            for metric in self.metrics:
                try:
                    if metric.name == "Spatial Consistency" and hasattr(model, 'coordinates_'):
                        # Special handling for spatial consistency
                        value = metric.compute(y_test, y_pred_binary, model.coordinates_)
                    else:
                        value = metric.compute(y_test, y_pred_binary, y_scores)
                    result.add_metric(metric.name, value)
                except Exception as e:
                    self.logger.warning(f"Failed to compute {metric.name}: {e}")
                    result.add_metric(metric.name, 0.0)
            
            # Add confusion matrix and classification report
            result.add_confusion_matrix(y_test, y_pred_binary)
            
            # Add metadata
            result.metadata.update({
                'n_samples': len(y_test),
                'n_anomalies': int(np.sum(y_test)),
                'anomaly_rate': float(np.mean(y_test)),
                'prediction_anomaly_rate': float(np.mean(y_pred_binary))
            })
            
            # Store result
            self.results.append(result)
            
            self.logger.info(f"Model {model_name} evaluated successfully")
            return result
    
    def cross_validate_model(self, model: Any, X: Union[np.ndarray, pd.DataFrame],
                           y: np.ndarray, model_name: str,
                           cv_folds: int = 5, time_series: bool = True) -> Dict[str, Any]:
        """Perform cross-validation evaluation.
        
        Args:
            model: Model to evaluate.
            X: Features.
            y: Labels.
            model_name: Name of the model.
            cv_folds: Number of CV folds.
            time_series: Whether to use time series split.
            
        Returns:
            Cross-validation results.
        """
        with log_operation(f"Cross-validating model {model_name}", self.logger.name):
            # Choose cross-validation strategy
            if time_series:
                cv = TimeSeriesSplit(n_splits=cv_folds)
            else:
                from sklearn.model_selection import StratifiedKFold
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            
            # Perform cross-validation for each metric
            cv_results = {}
            
            for metric in self.metrics:
                if metric.name in ['AUC-ROC', 'Average Precision']:
                    # Use sklearn's cross_val_score for these metrics
                    scoring = 'roc_auc' if metric.name == 'AUC-ROC' else 'average_precision'
                    try:
                        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
                        cv_results[metric.name] = {
                            'mean': float(np.mean(scores)),
                            'std': float(np.std(scores)),
                            'scores': scores.tolist()
                        }
                    except Exception as e:
                        self.logger.warning(f"CV failed for {metric.name}: {e}")
                        cv_results[metric.name] = {'mean': 0.0, 'std': 0.0, 'scores': []}
                else:
                    # Manual cross-validation for custom metrics
                    scores = []
                    for train_idx, test_idx in cv.split(X, y):
                        try:
                            if isinstance(X, pd.DataFrame):
                                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                            else:
                                X_train, X_test = X[train_idx], X[test_idx]
                            
                            y_train, y_test = y[train_idx], y[test_idx]
                            
                            # Train model
                            model_copy = self._clone_model(model)
                            model_copy.fit(X_train, y_train)
                            
                            # Predict
                            y_pred = model_copy.predict(X_test)
                            
                            # Get scores if available
                            y_scores = None
                            if hasattr(model_copy, 'predict_proba'):
                                y_scores = model_copy.predict_proba(X_test)[:, 1]
                            elif hasattr(model_copy, 'decision_function'):
                                y_scores = model_copy.decision_function(X_test)
                            
                            # Compute metric
                            score = metric.compute(y_test, y_pred, y_scores)
                            scores.append(score)
                            
                        except Exception as e:
                            self.logger.warning(f"CV fold failed for {metric.name}: {e}")
                            scores.append(0.0)
                    
                    cv_results[metric.name] = {
                        'mean': float(np.mean(scores)),
                        'std': float(np.std(scores)),
                        'scores': scores
                    }
            
            self.logger.info(f"Cross-validation completed for {model_name}")
            return cv_results
    
    def _clone_model(self, model: Any) -> Any:
        """Clone a model for cross-validation.
        
        Args:
            model: Model to clone.
            
        Returns:
            Cloned model.
        """
        try:
            from sklearn.base import clone
            return clone(model)
        except:
            # Fallback: try to create new instance
            try:
                return model.__class__(**model.get_params())
            except:
                # Last resort: return original model (not ideal for CV)
                self.logger.warning("Could not clone model, using original")
                return model
    
    def compare_models(self, results: List[EvaluationResult],
                      primary_metric: str = "F1-Score") -> pd.DataFrame:
        """Compare multiple model results.
        
        Args:
            results: List of evaluation results.
            primary_metric: Primary metric for ranking.
            
        Returns:
            Comparison DataFrame.
        """
        comparison_data = []
        
        for result in results:
            row = {
                'Model': result.model_name,
                'Dataset': result.dataset_name,
                'Timestamp': result.timestamp
            }
            row.update(result.metrics)
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Sort by primary metric
        if primary_metric in df.columns:
            ascending = not any(m.higher_is_better for m in self.metrics 
                              if m.name == primary_metric)
            df = df.sort_values(primary_metric, ascending=ascending)
        
        return df
    
    def create_evaluation_report(self, results: List[EvaluationResult],
                               output_path: Optional[str] = None) -> str:
        """Create comprehensive evaluation report.
        
        Args:
            results: List of evaluation results.
            output_path: Output file path.
            
        Returns:
            Path to generated report.
        """
        if output_path is None:
            output_path = f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        # Create comparison DataFrame
        comparison_df = self.compare_models(results)
        
        # Create visualizations
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Model Performance Comparison',
                'Precision vs Recall',
                'ROC Curves Comparison',
                'Metric Distribution'
            ],
            specs=[
                [{'type': 'bar'}, {'type': 'scatter'}],
                [{'type': 'scatter'}, {'type': 'box'}]
            ]
        )
        
        # Model performance comparison
        if 'F1-Score' in comparison_df.columns:
            fig.add_trace(
                go.Bar(
                    x=comparison_df['Model'],
                    y=comparison_df['F1-Score'],
                    name='F1-Score',
                    marker_color='lightblue'
                ),
                row=1, col=1
            )
        
        # Precision vs Recall
        if 'Precision' in comparison_df.columns and 'Recall' in comparison_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=comparison_df['Recall'],
                    y=comparison_df['Precision'],
                    mode='markers+text',
                    text=comparison_df['Model'],
                    textposition='top center',
                    name='Models',
                    marker=dict(size=10, color='red')
                ),
                row=1, col=2
            )
        
        # Metric distribution (box plot)
        metric_cols = [col for col in comparison_df.columns 
                      if col not in ['Model', 'Dataset', 'Timestamp']]
        
        for i, metric in enumerate(metric_cols[:4]):  # Limit to 4 metrics
            if metric in comparison_df.columns:
                fig.add_trace(
                    go.Box(
                        y=comparison_df[metric],
                        name=metric,
                        boxpoints='all'
                    ),
                    row=2, col=2
                )
        
        # Update layout
        fig.update_layout(
            title='Model Evaluation Report',
            height=800,
            showlegend=True
        )
        
        # Create HTML report
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Model Evaluation Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .best {{ background-color: #d4edda; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🔍 Model Evaluation Report</h1>
                <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                <p>Number of models evaluated: {len(results)}</p>
            </div>
            
            <div class="section">
                <h2>Model Comparison Summary</h2>
                {comparison_df.to_html(classes='table', table_id='comparison_table', escape=False)}
            </div>
            
            <div class="section">
                <h2>Performance Visualizations</h2>
                <div id="plotly-div"></div>
            </div>
            
            <div class="section">
                <h2>Individual Model Details</h2>
        """
        
        # Add individual model details
        for result in results:
            html_content += f"""
                <h3>{result.model_name} - {result.dataset_name}</h3>
                <p><strong>Evaluation Time:</strong> {result.timestamp.strftime('%Y-%m-%d %H:%M:%S')}</p>
                <h4>Metrics:</h4>
                <ul>
            """
            
            for metric_name, value in result.metrics.items():
                html_content += f"<li><strong>{metric_name}:</strong> {value:.4f}</li>"
            
            html_content += "</ul>"
            
            if result.classification_report:
                html_content += f"""
                <h4>Classification Report:</h4>
                <pre>{result.classification_report}</pre>
                """
        
        # Close HTML
        html_content += """
            </div>
            
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <script>
        """
        
        # Add Plotly figure
        html_content += f"Plotly.newPlot('plotly-div', {fig.to_json()});"
        
        html_content += """
            </script>
        </body>
        </html>
        """
        
        # Save report
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        self.logger.info(f"Evaluation report saved to {output_path}")
        return output_path


class BenchmarkSuite:
    """Comprehensive benchmarking suite for anomaly detection models."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize benchmark suite.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or get_config().get('benchmarking', {})
        self.logger = get_logger("cad.benchmarking")
        self.evaluator = ModelEvaluator()
        
        # Benchmark datasets and scenarios
        self.benchmark_scenarios = self._initialize_scenarios()
    
    def _initialize_scenarios(self) -> Dict[str, Dict[str, Any]]:
        """Initialize benchmark scenarios.
        
        Returns:
            Dictionary of benchmark scenarios.
        """
        scenarios = {
            'temperature_extremes': {
                'description': 'Temperature extreme events detection',
                'variables': ['temperature'],
                'anomaly_types': ['point', 'contextual'],
                'difficulty': 'medium'
            },
            'precipitation_patterns': {
                'description': 'Unusual precipitation pattern detection',
                'variables': ['precipitation'],
                'anomaly_types': ['collective', 'seasonal'],
                'difficulty': 'high'
            },
            'pressure_systems': {
                'description': 'Atmospheric pressure anomaly detection',
                'variables': ['pressure'],
                'anomaly_types': ['point', 'collective'],
                'difficulty': 'medium'
            },
            'multi_variable': {
                'description': 'Multi-variable climate anomaly detection',
                'variables': ['temperature', 'precipitation', 'pressure'],
                'anomaly_types': ['point', 'contextual', 'collective'],
                'difficulty': 'high'
            }
        }
        
        return scenarios
    
    def run_benchmark(self, models: Dict[str, Any], 
                     datasets: Dict[str, Tuple[Any, np.ndarray]],
                     scenarios: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run comprehensive benchmark.
        
        Args:
            models: Dictionary of models to benchmark.
            datasets: Dictionary of datasets (X, y) pairs.
            scenarios: List of scenarios to run. If None, runs all.
            
        Returns:
            Benchmark results.
        """
        with log_operation("Running benchmark suite", self.logger.name):
            if scenarios is None:
                scenarios = list(self.benchmark_scenarios.keys())
            
            benchmark_results = {
                'timestamp': datetime.now().isoformat(),
                'scenarios': {},
                'summary': {}
            }
            
            all_results = []
            
            # Run each scenario
            for scenario_name in scenarios:
                if scenario_name not in self.benchmark_scenarios:
                    self.logger.warning(f"Unknown scenario: {scenario_name}")
                    continue
                
                scenario_info = self.benchmark_scenarios[scenario_name]
                self.logger.info(f"Running scenario: {scenario_name}")
                
                scenario_results = {
                    'description': scenario_info['description'],
                    'models': {}
                }
                
                # Test each model on relevant datasets
                for model_name, model in models.items():
                    model_results = []
                    
                    for dataset_name, (X, y) in datasets.items():
                        # Check if dataset is relevant for this scenario
                        if self._is_dataset_relevant(dataset_name, scenario_info):
                            try:
                                # Evaluate model
                                result = self.evaluator.evaluate_model(
                                    model, X, y, model_name, 
                                    f"{scenario_name}_{dataset_name}"
                                )
                                model_results.append(result)
                                all_results.append(result)
                                
                            except Exception as e:
                                self.logger.error(
                                    f"Failed to evaluate {model_name} on {dataset_name}: {e}"
                                )
                    
                    scenario_results['models'][model_name] = model_results
                
                benchmark_results['scenarios'][scenario_name] = scenario_results
            
            # Create summary
            benchmark_results['summary'] = self._create_benchmark_summary(all_results)
            
            self.logger.info("Benchmark suite completed")
            return benchmark_results
    
    def _is_dataset_relevant(self, dataset_name: str, scenario_info: Dict[str, Any]) -> bool:
        """Check if dataset is relevant for scenario.
        
        Args:
            dataset_name: Name of the dataset.
            scenario_info: Scenario information.
            
        Returns:
            True if dataset is relevant.
        """
        # Simple heuristic: check if any scenario variables are in dataset name
        dataset_lower = dataset_name.lower()
        for variable in scenario_info['variables']:
            if variable.lower() in dataset_lower:
                return True
        return True  # Default to True if no specific matching
    
    def _create_benchmark_summary(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Create benchmark summary.
        
        Args:
            results: List of all evaluation results.
            
        Returns:
            Summary dictionary.
        """
        if not results:
            return {'message': 'No results to summarize'}
        
        # Group results by model
        model_results = {}
        for result in results:
            if result.model_name not in model_results:
                model_results[result.model_name] = []
            model_results[result.model_name].append(result)
        
        # Calculate average metrics per model
        summary = {
            'total_evaluations': len(results),
            'models_tested': len(model_results),
            'model_performance': {}
        }
        
        for model_name, model_res in model_results.items():
            # Calculate average metrics
            avg_metrics = {}
            for metric_name in model_res[0].metrics.keys():
                values = [r.metrics[metric_name] for r in model_res if metric_name in r.metrics]
                avg_metrics[metric_name] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values))
                }
            
            summary['model_performance'][model_name] = {
                'evaluations': len(model_res),
                'avg_metrics': avg_metrics
            }
        
        # Find best performing model
        if 'F1-Score' in model_res[0].metrics:
            best_model = max(model_results.keys(), 
                           key=lambda m: summary['model_performance'][m]['avg_metrics']['F1-Score']['mean'])
            summary['best_model'] = {
                'name': best_model,
                'f1_score': summary['model_performance'][best_model]['avg_metrics']['F1-Score']['mean']
            }
        
        return summary
    
    def save_benchmark_results(self, results: Dict[str, Any], 
                             output_path: str) -> None:
        """Save benchmark results to file.
        
        Args:
            results: Benchmark results.
            output_path: Output file path.
        """
        # Convert EvaluationResult objects to dictionaries
        serializable_results = results.copy()
        
        for scenario_name, scenario_data in serializable_results['scenarios'].items():
            for model_name, model_results in scenario_data['models'].items():
                scenario_data['models'][model_name] = [
                    result.to_dict() for result in model_results
                ]
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        self.logger.info(f"Benchmark results saved to {output_path}")


# Convenience functions
def evaluate_anomaly_model(model: Any, X_test: Union[np.ndarray, pd.DataFrame],
                          y_test: np.ndarray, model_name: str) -> EvaluationResult:
    """Quick model evaluation function.
    
    Args:
        model: Trained model.
        X_test: Test features.
        y_test: Test labels.
        model_name: Model name.
        
    Returns:
        Evaluation results.
    """
    evaluator = ModelEvaluator()
    return evaluator.evaluate_model(model, X_test, y_test, model_name)


def compare_anomaly_models(models: Dict[str, Any], 
                          X_test: Union[np.ndarray, pd.DataFrame],
                          y_test: np.ndarray) -> pd.DataFrame:
    """Compare multiple anomaly detection models.
    
    Args:
        models: Dictionary of models to compare.
        X_test: Test features.
        y_test: Test labels.
        
    Returns:
        Comparison DataFrame.
    """
    evaluator = ModelEvaluator()
    results = []
    
    for name, model in models.items():
        result = evaluator.evaluate_model(model, X_test, y_test, name)
        results.append(result)
    
    return evaluator.compare_models(results)


def create_evaluation_dashboard(results: List[EvaluationResult],
                              output_path: Optional[str] = None) -> str:
    """Create evaluation dashboard.
    
    Args:
        results: List of evaluation results.
        output_path: Output file path.
        
    Returns:
        Path to generated dashboard.
    """
    evaluator = ModelEvaluator()
    return evaluator.create_evaluation_report(results, output_path)