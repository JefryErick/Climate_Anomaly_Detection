"""Anomaly detection algorithms for ClimateAnomalyDetector.

This module implements spatial, temporal, and hybrid anomaly detection
algorithms specifically designed for climate data analysis.
"""

import numpy as np
import pandas as pd
import xarray as xr
from typing import Dict, List, Optional, Union, Tuple, Any
from abc import ABC, abstractmethod
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import stats
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings

from ..utils.logger import get_logger, log_operation
from ..utils.config import get_config


class AnomalyDetector(ABC):
    """Abstract base class for anomaly detectors."""
    
    def __init__(self, detector_id: str, config: Dict[str, Any]):
        """Initialize anomaly detector.
        
        Args:
            detector_id: Unique identifier for the detector.
            config: Configuration dictionary for the detector.
        """
        self.detector_id = detector_id
        self.config = config
        self.logger = get_logger(f"cad.anomaly.{detector_id}")
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> 'AnomalyDetector':
        """Fit the anomaly detector to training data.
        
        Args:
            data: Training data.
            **kwargs: Additional fitting parameters.
            
        Returns:
            Fitted detector instance.
        """
        pass
    
    @abstractmethod
    def detect(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> Union[pd.DataFrame, xr.Dataset]:
        """Detect anomalies in data.
        
        Args:
            data: Data to analyze for anomalies.
            **kwargs: Additional detection parameters.
            
        Returns:
            Anomaly scores or binary anomaly indicators.
        """
        pass
    
    def predict(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> Union[pd.DataFrame, xr.Dataset]:
        """Alias for detect method."""
        return self.detect(data, **kwargs)


class SpatialAnomalyDetector(AnomalyDetector):
    """Spatial anomaly detector using Isolation Forest and spatial statistics."""
    
    def __init__(self, detector_id: str = "spatial", config: Optional[Dict[str, Any]] = None):
        """Initialize spatial anomaly detector.
        
        Args:
            detector_id: Detector identifier.
            config: Configuration dictionary.
        """
        default_config = {
            'algorithm': 'isolation_forest',
            'contamination': 0.1,
            'n_estimators': 100,
            'spatial_window': 3,
            'use_pca': True,
            'n_components': 0.95
        }
        config = {**default_config, **(config or {})}
        super().__init__(detector_id, config)
        
        self.model = None
        self.scaler = StandardScaler()
        self.pca = None
    
    def fit(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> 'SpatialAnomalyDetector':
        """Fit spatial anomaly detector.
        
        Args:
            data: Training data with spatial dimensions.
            **kwargs: Additional fitting parameters.
            
        Returns:
            Fitted detector instance.
        """
        with log_operation("Fitting spatial anomaly detector", self.logger.name):
            if isinstance(data, xr.Dataset):
                # Convert to spatial feature matrix
                features = self._extract_spatial_features(data)
            elif isinstance(data, pd.DataFrame):
                features = data.select_dtypes(include=[np.number]).values
            else:
                raise ValueError("Data must be DataFrame or Dataset")
            
            # Scale features
            features_scaled = self.scaler.fit_transform(features)
            
            # Apply PCA if configured
            if self.config['use_pca']:
                n_components = self.config['n_components']
                if isinstance(n_components, float) and n_components < 1.0:
                    # Keep components that explain this fraction of variance
                    self.pca = PCA(n_components=n_components)
                else:
                    self.pca = PCA(n_components=n_components)
                
                features_scaled = self.pca.fit_transform(features_scaled)
                self.logger.info(f"PCA reduced features from {features.shape[1]} to {features_scaled.shape[1]}")
            
            # Initialize and fit model
            algorithm = self.config['algorithm']
            if algorithm == 'isolation_forest':
                self.model = IsolationForest(
                    contamination=self.config['contamination'],
                    n_estimators=self.config['n_estimators'],
                    random_state=42
                )
            elif algorithm == 'one_class_svm':
                self.model = OneClassSVM(
                    nu=self.config['contamination'],
                    gamma='scale'
                )
            elif algorithm == 'lof':
                self.model = LocalOutlierFactor(
                    contamination=self.config['contamination'],
                    novelty=True
                )
            else:
                raise ValueError(f"Unknown algorithm: {algorithm}")
            
            self.model.fit(features_scaled)
            self.is_fitted = True
            
            self.logger.info(f"Fitted {algorithm} with {features_scaled.shape[0]} samples")
            return self
    
    def detect(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> Union[pd.DataFrame, xr.Dataset]:
        """Detect spatial anomalies.
        
        Args:
            data: Data to analyze.
            **kwargs: Additional detection parameters.
            
        Returns:
            Anomaly scores and binary indicators.
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted before detection")
        
        with log_operation("Detecting spatial anomalies", self.logger.name):
            if isinstance(data, xr.Dataset):
                return self._detect_dataset(data, **kwargs)
            elif isinstance(data, pd.DataFrame):
                return self._detect_dataframe(data, **kwargs)
            else:
                raise ValueError("Data must be DataFrame or Dataset")
    
    def _extract_spatial_features(self, dataset: xr.Dataset) -> np.ndarray:
        """Extract spatial features from xarray Dataset.
        
        Args:
            dataset: Input dataset with spatial dimensions.
            
        Returns:
            Feature matrix for spatial analysis.
        """
        features_list = []
        
        for var_name, data_array in dataset.data_vars.items():
            if 'lat' in data_array.dims and 'lon' in data_array.dims:
                # Flatten spatial dimensions
                if 'time' in data_array.dims:
                    # Take mean over time for spatial pattern analysis
                    spatial_data = data_array.mean(dim='time')
                else:
                    spatial_data = data_array
                
                # Convert to feature vector
                features = spatial_data.values.flatten()
                
                # Remove NaN values
                features = features[~np.isnan(features)]
                features_list.append(features)
        
        if not features_list:
            raise ValueError("No spatial features found in dataset")
        
        # Combine all features
        min_length = min(len(f) for f in features_list)
        features_array = np.column_stack([f[:min_length] for f in features_list])
        
        return features_array
    
    def _detect_dataset(self, dataset: xr.Dataset, **kwargs) -> xr.Dataset:
        """Detect anomalies in xarray Dataset."""
        result_dataset = dataset.copy()
        
        for var_name, data_array in dataset.data_vars.items():
            if 'lat' in data_array.dims and 'lon' in data_array.dims:
                anomaly_scores = self._compute_spatial_anomaly_scores(data_array)
                
                # Add anomaly scores to result
                result_dataset[f"{var_name}_spatial_anomaly_score"] = anomaly_scores
                result_dataset[f"{var_name}_spatial_anomaly"] = anomaly_scores < 0
        
        return result_dataset
    
    def _detect_dataframe(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Detect anomalies in DataFrame."""
        features = df.select_dtypes(include=[np.number]).values
        features_scaled = self.scaler.transform(features)
        
        if self.pca is not None:
            features_scaled = self.pca.transform(features_scaled)
        
        # Get anomaly scores
        if hasattr(self.model, 'decision_function'):
            scores = self.model.decision_function(features_scaled)
        else:
            scores = self.model.score_samples(features_scaled)
        
        # Create result DataFrame
        result_df = df.copy()
        result_df['spatial_anomaly_score'] = scores
        result_df['spatial_anomaly'] = scores < 0
        
        return result_df
    
    def _compute_spatial_anomaly_scores(self, data_array: xr.DataArray) -> xr.DataArray:
        """Compute spatial anomaly scores for a data array."""
        if 'time' in data_array.dims:
            # Process each time step
            time_scores = []
            for t in data_array.time:
                spatial_slice = data_array.sel(time=t)
                features = spatial_slice.values.flatten()
                features = features[~np.isnan(features)].reshape(1, -1)
                
                if features.size > 0:
                    features_scaled = self.scaler.transform(features)
                    if self.pca is not None:
                        features_scaled = self.pca.transform(features_scaled)
                    
                    if hasattr(self.model, 'decision_function'):
                        score = self.model.decision_function(features_scaled)[0]
                    else:
                        score = self.model.score_samples(features_scaled)[0]
                else:
                    score = 0.0
                
                time_scores.append(score)
            
            # Create time series of scores
            scores_array = xr.DataArray(
                time_scores,
                coords={'time': data_array.time},
                dims=['time']
            )
        else:
            # Single spatial field
            features = data_array.values.flatten()
            features = features[~np.isnan(features)].reshape(1, -1)
            
            features_scaled = self.scaler.transform(features)
            if self.pca is not None:
                features_scaled = self.pca.transform(features_scaled)
            
            if hasattr(self.model, 'decision_function'):
                score = self.model.decision_function(features_scaled)[0]
            else:
                score = self.model.score_samples(features_scaled)[0]
            
            scores_array = xr.DataArray([score])
        
        return scores_array


class TemporalAnomalyDetector(AnomalyDetector):
    """Temporal anomaly detector using LSTM Autoencoder."""
    
    def __init__(self, detector_id: str = "temporal", config: Optional[Dict[str, Any]] = None):
        """Initialize temporal anomaly detector.
        
        Args:
            detector_id: Detector identifier.
            config: Configuration dictionary.
        """
        default_config = {
            'sequence_length': 30,
            'lstm_units': [64, 32],
            'dropout_rate': 0.2,
            'learning_rate': 0.001,
            'epochs': 100,
            'batch_size': 32,
            'validation_split': 0.2,
            'threshold_percentile': 95
        }
        config = {**default_config, **(config or {})}
        super().__init__(detector_id, config)
        
        self.model = None
        self.scaler = StandardScaler()
        self.threshold = None
    
    def fit(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> 'TemporalAnomalyDetector':
        """Fit temporal anomaly detector.
        
        Args:
            data: Training data with temporal dimension.
            **kwargs: Additional fitting parameters.
            
        Returns:
            Fitted detector instance.
        """
        with log_operation("Fitting temporal anomaly detector", self.logger.name):
            # Prepare time series data
            if isinstance(data, xr.Dataset):
                time_series = self._extract_time_series(data)
            elif isinstance(data, pd.DataFrame):
                time_series = data.select_dtypes(include=[np.number]).values
            else:
                raise ValueError("Data must be DataFrame or Dataset")
            
            # Scale data
            time_series_scaled = self.scaler.fit_transform(time_series)
            
            # Create sequences
            X_train = self._create_sequences(time_series_scaled)
            
            # Build and train LSTM autoencoder
            self.model = self._build_lstm_autoencoder(X_train.shape[1], X_train.shape[2])
            
            # Train model
            history = self.model.fit(
                X_train, X_train,
                epochs=self.config['epochs'],
                batch_size=self.config['batch_size'],
                validation_split=self.config['validation_split'],
                verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)]
            )
            
            # Calculate reconstruction threshold
            train_predictions = self.model.predict(X_train, verbose=0)
            train_errors = np.mean(np.square(X_train - train_predictions), axis=(1, 2))
            self.threshold = np.percentile(train_errors, self.config['threshold_percentile'])
            
            self.is_fitted = True
            self.logger.info(
                f"Trained LSTM autoencoder with {X_train.shape[0]} sequences, "
                f"threshold: {self.threshold:.6f}"
            )
            
            return self
    
    def detect(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> Union[pd.DataFrame, xr.Dataset]:
        """Detect temporal anomalies.
        
        Args:
            data: Data to analyze.
            **kwargs: Additional detection parameters.
            
        Returns:
            Anomaly scores and binary indicators.
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted before detection")
        
        with log_operation("Detecting temporal anomalies", self.logger.name):
            if isinstance(data, xr.Dataset):
                return self._detect_dataset(data, **kwargs)
            elif isinstance(data, pd.DataFrame):
                return self._detect_dataframe(data, **kwargs)
            else:
                raise ValueError("Data must be DataFrame or Dataset")
    
    def _extract_time_series(self, dataset: xr.Dataset) -> np.ndarray:
        """Extract time series from xarray Dataset.
        
        Args:
            dataset: Input dataset with time dimension.
            
        Returns:
            Time series matrix.
        """
        time_series_list = []
        
        for var_name, data_array in dataset.data_vars.items():
            if 'time' in data_array.dims:
                # Average over spatial dimensions if present
                if 'lat' in data_array.dims and 'lon' in data_array.dims:
                    ts = data_array.mean(dim=['lat', 'lon'])
                else:
                    ts = data_array
                
                # Convert to numpy array
                ts_values = ts.values
                if ts_values.ndim == 1:
                    time_series_list.append(ts_values)
        
        if not time_series_list:
            raise ValueError("No time series found in dataset")
        
        # Combine time series
        min_length = min(len(ts) for ts in time_series_list)
        time_series_array = np.column_stack([ts[:min_length] for ts in time_series_list])
        
        return time_series_array
    
    def _create_sequences(self, data: np.ndarray) -> np.ndarray:
        """Create sequences for LSTM training.
        
        Args:
            data: Time series data.
            
        Returns:
            Sequence array for LSTM.
        """
        sequence_length = self.config['sequence_length']
        sequences = []
        
        for i in range(len(data) - sequence_length + 1):
            sequences.append(data[i:i + sequence_length])
        
        return np.array(sequences)
    
    def _build_lstm_autoencoder(self, sequence_length: int, n_features: int) -> keras.Model:
        """Build LSTM autoencoder model.
        
        Args:
            sequence_length: Length of input sequences.
            n_features: Number of features.
            
        Returns:
            Compiled LSTM autoencoder model.
        """
        # Input layer
        inputs = keras.Input(shape=(sequence_length, n_features))
        
        # Encoder
        x = inputs
        lstm_units = self.config['lstm_units']
        
        for i, units in enumerate(lstm_units):
            return_sequences = i < len(lstm_units) - 1
            x = layers.LSTM(
                units,
                return_sequences=return_sequences,
                dropout=self.config['dropout_rate']
            )(x)
        
        # Repeat vector to match decoder input
        encoded = layers.RepeatVector(sequence_length)(x)
        
        # Decoder
        for i, units in enumerate(reversed(lstm_units)):
            return_sequences = True
            x = layers.LSTM(
                units,
                return_sequences=return_sequences,
                dropout=self.config['dropout_rate']
            )(encoded if i == 0 else x)
        
        # Output layer
        outputs = layers.TimeDistributed(layers.Dense(n_features))(x)
        
        # Create and compile model
        model = keras.Model(inputs, outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='mse'
        )
        
        return model
    
    def _detect_dataset(self, dataset: xr.Dataset, **kwargs) -> xr.Dataset:
        """Detect anomalies in xarray Dataset."""
        result_dataset = dataset.copy()
        
        # Extract time series
        time_series = self._extract_time_series(dataset)
        time_series_scaled = self.scaler.transform(time_series)
        
        # Create sequences
        X_test = self._create_sequences(time_series_scaled)
        
        # Get predictions and compute errors
        predictions = self.model.predict(X_test, verbose=0)
        errors = np.mean(np.square(X_test - predictions), axis=(1, 2))
        
        # Create anomaly indicators
        anomalies = errors > self.threshold
        
        # Pad to match original time dimension
        sequence_length = self.config['sequence_length']
        padded_errors = np.concatenate([np.full(sequence_length - 1, np.nan), errors])
        padded_anomalies = np.concatenate([np.full(sequence_length - 1, False), anomalies])
        
        # Add to result dataset
        time_coord = dataset.coords['time']
        result_dataset['temporal_anomaly_score'] = (['time'], padded_errors)
        result_dataset['temporal_anomaly'] = (['time'], padded_anomalies)
        
        return result_dataset
    
    def _detect_dataframe(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Detect anomalies in DataFrame."""
        time_series = df.select_dtypes(include=[np.number]).values
        time_series_scaled = self.scaler.transform(time_series)
        
        # Create sequences
        X_test = self._create_sequences(time_series_scaled)
        
        # Get predictions and compute errors
        predictions = self.model.predict(X_test, verbose=0)
        errors = np.mean(np.square(X_test - predictions), axis=(1, 2))
        
        # Create anomaly indicators
        anomalies = errors > self.threshold
        
        # Pad to match original length
        sequence_length = self.config['sequence_length']
        padded_errors = np.concatenate([np.full(sequence_length - 1, np.nan), errors])
        padded_anomalies = np.concatenate([np.full(sequence_length - 1, False), anomalies])
        
        # Create result DataFrame
        result_df = df.copy()
        result_df['temporal_anomaly_score'] = padded_errors
        result_df['temporal_anomaly'] = padded_anomalies
        
        return result_df


class HybridAnomalyDetector(AnomalyDetector):
    """Hybrid anomaly detector combining spatial and temporal detection."""
    
    def __init__(self, detector_id: str = "hybrid", config: Optional[Dict[str, Any]] = None):
        """Initialize hybrid anomaly detector.
        
        Args:
            detector_id: Detector identifier.
            config: Configuration dictionary.
        """
        default_config = {
            'spatial_weight': 0.5,
            'temporal_weight': 0.5,
            'fusion_method': 'weighted_average',
            'spatial_config': {},
            'temporal_config': {}
        }
        config = {**default_config, **(config or {})}
        super().__init__(detector_id, config)
        
        # Initialize component detectors
        self.spatial_detector = SpatialAnomalyDetector(
            "spatial", self.config['spatial_config']
        )
        self.temporal_detector = TemporalAnomalyDetector(
            "temporal", self.config['temporal_config']
        )
    
    def fit(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> 'HybridAnomalyDetector':
        """Fit hybrid anomaly detector.
        
        Args:
            data: Training data.
            **kwargs: Additional fitting parameters.
            
        Returns:
            Fitted detector instance.
        """
        with log_operation("Fitting hybrid anomaly detector", self.logger.name):
            # Fit component detectors
            self.spatial_detector.fit(data, **kwargs)
            self.temporal_detector.fit(data, **kwargs)
            
            self.is_fitted = True
            self.logger.info("Fitted spatial and temporal components")
            
            return self
    
    def detect(self, data: Union[pd.DataFrame, xr.Dataset], **kwargs) -> Union[pd.DataFrame, xr.Dataset]:
        """Detect anomalies using hybrid approach.
        
        Args:
            data: Data to analyze.
            **kwargs: Additional detection parameters.
            
        Returns:
            Combined anomaly scores and indicators.
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted before detection")
        
        with log_operation("Detecting anomalies with hybrid approach", self.logger.name):
            # Get spatial anomalies
            spatial_results = self.spatial_detector.detect(data, **kwargs)
            
            # Get temporal anomalies
            temporal_results = self.temporal_detector.detect(data, **kwargs)
            
            # Combine results
            if isinstance(data, xr.Dataset):
                return self._combine_dataset_results(spatial_results, temporal_results)
            elif isinstance(data, pd.DataFrame):
                return self._combine_dataframe_results(spatial_results, temporal_results)
            else:
                raise ValueError("Data must be DataFrame or Dataset")
    
    def _combine_dataset_results(self, spatial_results: xr.Dataset, 
                               temporal_results: xr.Dataset) -> xr.Dataset:
        """Combine spatial and temporal results for Dataset."""
        combined_results = spatial_results.copy()
        
        # Add temporal results
        for var in temporal_results.data_vars:
            if var not in combined_results:
                combined_results[var] = temporal_results[var]
        
        # Compute hybrid scores
        fusion_method = self.config['fusion_method']
        spatial_weight = self.config['spatial_weight']
        temporal_weight = self.config['temporal_weight']
        
        if fusion_method == 'weighted_average':
            # Find spatial and temporal score variables
            spatial_scores = [var for var in combined_results.data_vars 
                            if 'spatial_anomaly_score' in var]
            temporal_score = 'temporal_anomaly_score'
            
            if spatial_scores and temporal_score in combined_results:
                for spatial_score in spatial_scores:
                    var_name = spatial_score.replace('_spatial_anomaly_score', '')
                    
                    # Normalize scores to [0, 1] range
                    spatial_norm = self._normalize_scores(combined_results[spatial_score])
                    temporal_norm = self._normalize_scores(combined_results[temporal_score])
                    
                    # Weighted combination
                    hybrid_score = (spatial_weight * spatial_norm + 
                                  temporal_weight * temporal_norm)
                    
                    combined_results[f"{var_name}_hybrid_anomaly_score"] = hybrid_score
                    combined_results[f"{var_name}_hybrid_anomaly"] = hybrid_score > 0.5
        
        return combined_results
    
    def _combine_dataframe_results(self, spatial_results: pd.DataFrame, 
                                 temporal_results: pd.DataFrame) -> pd.DataFrame:
        """Combine spatial and temporal results for DataFrame."""
        combined_results = spatial_results.copy()
        
        # Add temporal columns
        temporal_cols = ['temporal_anomaly_score', 'temporal_anomaly']
        for col in temporal_cols:
            if col in temporal_results.columns:
                combined_results[col] = temporal_results[col]
        
        # Compute hybrid scores
        fusion_method = self.config['fusion_method']
        spatial_weight = self.config['spatial_weight']
        temporal_weight = self.config['temporal_weight']
        
        if (fusion_method == 'weighted_average' and 
            'spatial_anomaly_score' in combined_results.columns and 
            'temporal_anomaly_score' in combined_results.columns):
            
            # Normalize scores
            spatial_norm = self._normalize_scores(combined_results['spatial_anomaly_score'])
            temporal_norm = self._normalize_scores(combined_results['temporal_anomaly_score'])
            
            # Weighted combination
            hybrid_score = (spatial_weight * spatial_norm + 
                          temporal_weight * temporal_norm)
            
            combined_results['hybrid_anomaly_score'] = hybrid_score
            combined_results['hybrid_anomaly'] = hybrid_score > 0.5
        
        return combined_results
    
    def _normalize_scores(self, scores: Union[pd.Series, xr.DataArray]) -> Union[pd.Series, xr.DataArray]:
        """Normalize anomaly scores to [0, 1] range.
        
        Args:
            scores: Anomaly scores to normalize.
            
        Returns:
            Normalized scores.
        """
        # Handle NaN values
        valid_scores = scores.dropna() if hasattr(scores, 'dropna') else scores[~np.isnan(scores)]
        
        if len(valid_scores) == 0:
            return scores * 0  # Return zeros if all NaN
        
        min_score = valid_scores.min()
        max_score = valid_scores.max()
        
        if max_score == min_score:
            return scores * 0 + 0.5  # Return 0.5 if all scores are the same
        
        normalized = (scores - min_score) / (max_score - min_score)
        return normalized


# Factory function
def create_anomaly_detector(detector_type: str, config: Optional[Dict[str, Any]] = None) -> AnomalyDetector:
    """Create an anomaly detector of the specified type.
    
    Args:
        detector_type: Type of detector ('spatial', 'temporal', 'hybrid').
        config: Configuration dictionary.
        
    Returns:
        Configured anomaly detector.
    """
    if detector_type == 'spatial':
        return SpatialAnomalyDetector(config=config)
    elif detector_type == 'temporal':
        return TemporalAnomalyDetector(config=config)
    elif detector_type == 'hybrid':
        return HybridAnomalyDetector(config=config)
    else:
        raise ValueError(f"Unknown detector type: {detector_type}")


# Convenience functions
def detect_spatial_anomalies(data: Union[pd.DataFrame, xr.Dataset], 
                           **config) -> Union[pd.DataFrame, xr.Dataset]:
    """Quick spatial anomaly detection.
    
    Args:
        data: Input data.
        **config: Configuration parameters.
        
    Returns:
        Data with spatial anomaly indicators.
    """
    detector = SpatialAnomalyDetector(config=config)
    detector.fit(data)
    return detector.detect(data)


def detect_temporal_anomalies(data: Union[pd.DataFrame, xr.Dataset], 
                            **config) -> Union[pd.DataFrame, xr.Dataset]:
    """Quick temporal anomaly detection.
    
    Args:
        data: Input data.
        **config: Configuration parameters.
        
    Returns:
        Data with temporal anomaly indicators.
    """
    detector = TemporalAnomalyDetector(config=config)
    detector.fit(data)
    return detector.detect(data)


def detect_hybrid_anomalies(data: Union[pd.DataFrame, xr.Dataset], 
                           **config) -> Union[pd.DataFrame, xr.Dataset]:
    """Quick hybrid anomaly detection.
    
    Args:
        data: Input data.
        **config: Configuration parameters.
        
    Returns:
        Data with hybrid anomaly indicators.
    """
    detector = HybridAnomalyDetector(config=config)
    detector.fit(data)
    return detector.detect(data)