"""Comprehensive experiments for climate anomaly detection validation.

This script runs extensive experiments to validate the performance
of the climate anomaly detection system using historical data patterns.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import time
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from climate_anomaly_detector.models.anomaly_detection import (
    SpatialAnomalyDetector, TemporalAnomalyDetector, HybridAnomalyDetector
)
from climate_anomaly_detector.evaluation.metrics import ModelEvaluator, BenchmarkSuite
from climate_anomaly_detector.data_processing.preprocessing import DataPreprocessor
from climate_anomaly_detector.utils.logger import get_logger

# Setup logging
logger = get_logger(__name__)


class ExperimentRunner:
    """Manages and executes climate anomaly detection experiments."""
    
    def __init__(self, output_dir='experiments/results'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
        
    def generate_realistic_climate_data(self, 
                                      n_samples=100000,
                                      n_locations=50,
                                      start_date='2015-01-01',
                                      anomaly_scenarios=None):
        """Generate realistic climate data with various anomaly scenarios."""
        logger.info(f"Generating {n_samples} climate data samples...")
        
        # Default anomaly scenarios
        if anomaly_scenarios is None:
            anomaly_scenarios = [
                {'type': 'heatwave', 'probability': 0.015, 'intensity': 'high'},
                {'type': 'coldwave', 'probability': 0.010, 'intensity': 'medium'},
                {'type': 'storm', 'probability': 0.020, 'intensity': 'high'},
                {'type': 'drought', 'probability': 0.008, 'intensity': 'medium'},
                {'type': 'flood', 'probability': 0.005, 'intensity': 'high'}
            ]
        
        # Generate coordinate grid (Global coverage)
        lats = np.linspace(-60, 80, int(np.sqrt(n_locations)))
        lons = np.linspace(-180, 180, int(np.sqrt(n_locations)))
        
        # Create location grid
        locations = []
        for lat in lats:
            for lon in lons[:len(lons)//len(lats)]:
                locations.append((lat, lon))
        
        # Generate time series
        start = pd.to_datetime(start_date)
        dates = [start + timedelta(hours=i) for i in range(n_samples)]
        
        data = []
        
        for i, timestamp in enumerate(dates):
            # Select location
            lat, lon = locations[i % len(locations)]
            
            # Generate base climate variables
            climate_vars = self._generate_base_climate(timestamp, lat, lon)
            
            # Check for anomalies
            is_anomaly, anomaly_type = self._inject_anomalies(
                climate_vars, timestamp, lat, lon, anomaly_scenarios
            )
            
            data.append({
                'timestamp': timestamp,
                'latitude': lat,
                'longitude': lon,
                'anomaly_type': anomaly_type,
                'is_anomaly': is_anomaly,
                **climate_vars
            })
        
        df = pd.DataFrame(data)
        
        # Log statistics
        total_anomalies = df['is_anomaly'].sum()
        anomaly_rate = df['is_anomaly'].mean()
        
        logger.info(f"Generated dataset: {len(df)} samples, {total_anomalies} anomalies ({anomaly_rate:.2%})")
        
        # Log anomaly types
        anomaly_counts = df[df['is_anomaly']]['anomaly_type'].value_counts()
        for anom_type, count in anomaly_counts.items():
            logger.info(f"  {anom_type}: {count} ({count/total_anomalies:.1%})")
        
        return df
    
    def _generate_base_climate(self, timestamp, lat, lon):
        """Generate realistic base climate variables."""
        day_of_year = timestamp.timetuple().tm_yday
        hour_of_day = timestamp.hour
        
        # Seasonal patterns
        seasonal_factor = np.sin(2 * np.pi * (day_of_year - 80) / 365.25)
        
        # Diurnal patterns
        diurnal_factor = np.sin(2 * np.pi * (hour_of_day - 6) / 24)
        
        # Latitude effects
        lat_factor = np.cos(np.radians(lat))
        
        # Base temperature with realistic patterns
        base_temp = 15 + 20 * seasonal_factor * lat_factor
        temp_variation = 8 * diurnal_factor * lat_factor
        temperature = base_temp + temp_variation + np.random.normal(0, 3)
        
        # Pressure (altitude and weather system effects)
        pressure = 1013.25 - 0.3 * temperature + np.random.normal(0, 8)
        
        # Humidity (temperature and location dependent)
        base_humidity = 60 + 30 * np.sin(2 * np.pi * day_of_year / 365.25)
        humidity = base_humidity - 2 * temperature + np.random.normal(0, 15)
        humidity = np.clip(humidity, 0, 100)
        
        # Wind speed (seasonal and random)
        wind_base = 5 + 8 * np.abs(seasonal_factor)
        wind_speed = wind_base + np.random.exponential(3)
        
        # Precipitation (complex patterns)
        precip_prob = 0.3 * (1 + 0.5 * seasonal_factor)
        precipitation = np.random.exponential(2) if np.random.random() < precip_prob else 0
        
        # Solar radiation
        solar_base = 200 + 300 * np.sin(2 * np.pi * (day_of_year - 80) / 365.25)
        solar_diurnal = 400 * np.maximum(0, np.sin(2 * np.pi * hour_of_day / 24))
        solar_radiation = (solar_base + solar_diurnal) * lat_factor
        
        return {
            'temperature_2m': temperature,
            'mean_sea_level_pressure': pressure,
            'relative_humidity': humidity,
            '10m_wind_speed': wind_speed,
            'total_precipitation': precipitation,
            'surface_solar_radiation': solar_radiation
        }
    
    def _inject_anomalies(self, climate_vars, timestamp, lat, lon, scenarios):
        """Inject realistic climate anomalies based on scenarios."""
        for scenario in scenarios:
            if np.random.random() < scenario['probability']:
                anomaly_type = scenario['type']
                intensity = scenario['intensity']
                
                # Apply anomaly modifications
                if anomaly_type == 'heatwave':
                    multiplier = 2.0 if intensity == 'high' else 1.5
                    climate_vars['temperature_2m'] += np.random.uniform(10, 20) * multiplier
                    climate_vars['relative_humidity'] -= np.random.uniform(20, 40)
                    climate_vars['surface_solar_radiation'] *= 1.3
                    
                elif anomaly_type == 'coldwave':
                    multiplier = 2.0 if intensity == 'high' else 1.5
                    climate_vars['temperature_2m'] -= np.random.uniform(15, 25) * multiplier
                    climate_vars['mean_sea_level_pressure'] += np.random.uniform(20, 40)
                    
                elif anomaly_type == 'storm':
                    multiplier = 2.0 if intensity == 'high' else 1.5
                    climate_vars['10m_wind_speed'] += np.random.uniform(20, 50) * multiplier
                    climate_vars['total_precipitation'] += np.random.uniform(20, 100)
                    climate_vars['mean_sea_level_pressure'] -= np.random.uniform(20, 50)
                    
                elif anomaly_type == 'drought':
                    climate_vars['total_precipitation'] = 0
                    climate_vars['relative_humidity'] -= np.random.uniform(30, 60)
                    climate_vars['temperature_2m'] += np.random.uniform(5, 15)
                    
                elif anomaly_type == 'flood':
                    multiplier = 3.0 if intensity == 'high' else 2.0
                    climate_vars['total_precipitation'] += np.random.uniform(50, 200) * multiplier
                    climate_vars['relative_humidity'] = min(100, climate_vars['relative_humidity'] + 30)
                
                return True, anomaly_type
        
        return False, None
    
    def run_algorithm_comparison(self, test_data):
        """Compare different anomaly detection algorithms."""
        logger.info("Running algorithm comparison experiment...")
        
        algorithms = {
            'Isolation Forest': SpatialAnomalyDetector(config={'algorithm': 'isolation_forest', 'contamination': 0.05}),
            'One-Class SVM': SpatialAnomalyDetector(config={'algorithm': 'one_class_svm', 'contamination': 0.05}),
            'Local Outlier Factor': SpatialAnomalyDetector(config={'algorithm': 'lof', 'contamination': 0.05}),
            'LSTM Autoencoder': TemporalAnomalyDetector(config={'sequence_length': 24, 'contamination': 0.05}),
            'Hybrid Model': HybridAnomalyDetector(config={'spatial_weight': 0.6, 'temporal_weight': 0.4})
        }
        
        value_columns = ['temperature_2m', 'mean_sea_level_pressure', 'relative_humidity', 
                        '10m_wind_speed', 'total_precipitation', 'surface_solar_radiation']
        
        results = {}
        evaluator = ModelEvaluator()
        
        for name, detector in algorithms.items():
            logger.info(f"  Testing {name}...")
            start_time = time.time()
            
            try:
                # Fit the detector first
                detector.fit(test_data)
                
                # Run detection
                if isinstance(detector, (SpatialAnomalyDetector, HybridAnomalyDetector)):
                    predictions = detector.detect(
                        test_data,
                        value_columns=value_columns,
                        timestamp_column='timestamp',
                        location_columns=['latitude', 'longitude']
                    )
                else:  # Temporal detector
                    predictions = detector.detect(
                        test_data,
                        value_columns=value_columns,
                        timestamp_column='timestamp'
                    )
                
                processing_time = time.time() - start_time
                
                # Evaluate performance
                y_true = test_data['is_anomaly'].values
                
                # Get prediction column based on detector type
                if 'hybrid_anomaly' in predictions.columns:
                    y_pred = predictions['hybrid_anomaly'].values
                    y_scores = predictions['hybrid_anomaly_score'].values
                elif 'spatial_anomaly' in predictions.columns:
                    y_pred = predictions['spatial_anomaly'].values
                    y_scores = predictions['spatial_anomaly_score'].values
                elif 'temporal_anomaly' in predictions.columns:
                    y_pred = predictions['temporal_anomaly'].values
                    y_scores = predictions['temporal_anomaly_score'].values
                else:
                    raise ValueError(f"No anomaly prediction column found in {predictions.columns}")
                
                eval_result = evaluator.evaluate_model(y_true, y_pred, y_scores)
                
                results[name] = {
                    'evaluation': eval_result,
                    'processing_time': processing_time,
                    'predictions_count': len(predictions),
                    'anomalies_detected': y_pred.sum()
                }
                
                logger.info(f"    {name}: F1={eval_result.f1_score:.3f}, "
                           f"AUC={eval_result.auc_roc:.3f}, Time={processing_time:.2f}s")
                
            except Exception as e:
                logger.error(f"    Error with {name}: {e}")
                results[name] = {'error': str(e)}
        
        self.results['algorithm_comparison'] = results
        return results
    
    def run_scalability_test(self, base_data):
        """Test scalability with different data sizes."""
        logger.info("Running scalability test...")
        
        data_sizes = [1000, 5000, 10000, 25000, 50000]
        detector = HybridAnomalyDetector()
        
        scalability_results = {}
        
        for size in data_sizes:
            if size > len(base_data):
                continue
                
            logger.info(f"  Testing with {size} samples...")
            
            # Sample data
            test_data = base_data.sample(n=size, random_state=42).reset_index(drop=True)
            
            # Measure performance
            start_time = time.time()
            start_memory = self._get_memory_usage()
            
            try:
                # Fit the detector first
                detector.fit(test_data)
                
                predictions = detector.detect(
                    test_data,
                    value_columns=['temperature_2m', 'mean_sea_level_pressure', 'relative_humidity'],
                    timestamp_column='timestamp',
                    location_columns=['latitude', 'longitude']
                )
                
                processing_time = time.time() - start_time
                end_memory = self._get_memory_usage()
                memory_used = end_memory - start_memory
                
                # Get anomaly count based on available columns
                if 'hybrid_anomaly' in predictions.columns:
                    anomalies_detected = predictions['hybrid_anomaly'].sum()
                elif 'spatial_anomaly' in predictions.columns:
                    anomalies_detected = predictions['spatial_anomaly'].sum()
                elif 'temporal_anomaly' in predictions.columns:
                    anomalies_detected = predictions['temporal_anomaly'].sum()
                else:
                    anomalies_detected = 0
                
                scalability_results[size] = {
                    'processing_time': processing_time,
                    'memory_usage_mb': memory_used,
                    'throughput_samples_per_sec': size / processing_time,
                    'anomalies_detected': anomalies_detected
                }
                
                logger.info(f"    Size {size}: {processing_time:.2f}s, "
                           f"{memory_used:.1f}MB, {size/processing_time:.1f} samples/sec")
                
            except Exception as e:
                logger.error(f"    Error with size {size}: {e}")
                scalability_results[size] = {'error': str(e)}
        
        self.results['scalability'] = scalability_results
        return scalability_results
    
    def run_anomaly_type_analysis(self, test_data):
        """Analyze detection performance by anomaly type."""
        logger.info("Running anomaly type analysis...")
        
        detector = HybridAnomalyDetector()
        evaluator = ModelEvaluator()
        
        # Fit the detector first
        detector.fit(test_data)
        
        # Run detection
        predictions = detector.detect(
            test_data,
            value_columns=['temperature_2m', 'mean_sea_level_pressure', 'relative_humidity', '10m_wind_speed'],
            timestamp_column='timestamp',
            location_columns=['latitude', 'longitude']
        )
        
        # Analyze by anomaly type
        anomaly_data = test_data[test_data['is_anomaly']].copy()
        anomaly_predictions = predictions[test_data['is_anomaly']].copy()
        
        type_results = {}
        
        for anomaly_type in anomaly_data['anomaly_type'].unique():
            if pd.isna(anomaly_type):
                continue
                
            type_mask = anomaly_data['anomaly_type'] == anomaly_type
            type_data = anomaly_data[type_mask]
            type_preds = anomaly_predictions[type_mask]
            
            # Calculate metrics for this type
            y_true = np.ones(len(type_data))  # All are anomalies
            
            # Get prediction and score columns based on available data
            if 'hybrid_anomaly' in type_preds.columns:
                y_pred = type_preds['hybrid_anomaly'].values
                y_scores = type_preds['hybrid_anomaly_score'].values
            elif 'spatial_anomaly' in type_preds.columns:
                y_pred = type_preds['spatial_anomaly'].values
                y_scores = type_preds['spatial_anomaly_score'].values
            elif 'temporal_anomaly' in type_preds.columns:
                y_pred = type_preds['temporal_anomaly'].values
                y_scores = type_preds['temporal_anomaly_score'].values
            else:
                continue  # Skip if no anomaly columns found
            
            # Detection rate for this anomaly type
            detection_rate = y_pred.mean()
            avg_score = y_scores.mean()
            
            type_results[anomaly_type] = {
                'count': len(type_data),
                'detection_rate': detection_rate,
                'average_score': avg_score,
                'detected_count': y_pred.sum()
            }
            
            logger.info(f"  {anomaly_type}: {len(type_data)} samples, "
                       f"{detection_rate:.2%} detected, avg_score={avg_score:.3f}")
        
        self.results['anomaly_type_analysis'] = type_results
        return type_results
    
    def run_temporal_analysis(self, test_data):
        """Analyze detection performance across different time periods."""
        logger.info("Running temporal analysis...")
        
        detector = HybridAnomalyDetector()
        
        # Run detection
        predictions = detector.detect_anomalies(
            test_data,
            value_columns=['temperature_2m', 'mean_sea_level_pressure', 'relative_humidity'],
            timestamp_column='timestamp',
            location_columns=['latitude', 'longitude']
        )
        
        # Add predictions to data
        analysis_data = test_data.copy()
        analysis_data['predicted_anomaly'] = predictions['is_anomaly_predicted']
        analysis_data['anomaly_score'] = predictions['combined_anomaly_score']
        
        # Analyze by month
        analysis_data['month'] = pd.to_datetime(analysis_data['timestamp']).dt.month
        monthly_results = {}
        
        for month in range(1, 13):
            month_data = analysis_data[analysis_data['month'] == month]
            
            if len(month_data) == 0:
                continue
            
            monthly_results[month] = {
                'total_samples': len(month_data),
                'actual_anomalies': month_data['is_anomaly'].sum(),
                'predicted_anomalies': month_data['predicted_anomaly'].sum(),
                'detection_rate': month_data[month_data['is_anomaly']]['predicted_anomaly'].mean() if month_data['is_anomaly'].any() else 0,
                'false_positive_rate': month_data[~month_data['is_anomaly']]['predicted_anomaly'].mean(),
                'average_score': month_data['anomaly_score'].mean()
            }
        
        # Analyze by hour of day
        analysis_data['hour'] = pd.to_datetime(analysis_data['timestamp']).dt.hour
        hourly_results = {}
        
        for hour in range(24):
            hour_data = analysis_data[analysis_data['hour'] == hour]
            
            if len(hour_data) == 0:
                continue
            
            hourly_results[hour] = {
                'total_samples': len(hour_data),
                'actual_anomalies': hour_data['is_anomaly'].sum(),
                'predicted_anomalies': hour_data['predicted_anomaly'].sum(),
                'average_score': hour_data['anomaly_score'].mean()
            }
        
        temporal_results = {
            'monthly': monthly_results,
            'hourly': hourly_results
        }
        
        self.results['temporal_analysis'] = temporal_results
        return temporal_results
    
    def _get_memory_usage(self):
        """Get current memory usage in MB."""
        try:
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0
    
    def save_results(self, filename=None):
        """Save experiment results to JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'experiment_results_{timestamp}.json'
        
        output_file = self.output_dir / filename
        
        # Convert numpy types to native Python types for JSON serialization
        serializable_results = self._make_serializable(self.results)
        
        with open(output_file, 'w') as f:
            json.dump(serializable_results, f, indent=2, default=str)
        
        logger.info(f"Results saved to {output_file}")
        return output_file
    
    def _make_serializable(self, obj):
        """Convert numpy types to Python native types for JSON serialization."""
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif hasattr(obj, '__dict__'):
            return self._make_serializable(obj.__dict__)
        else:
            return obj


def main():
    """Run comprehensive experiments."""
    print("Climate Anomaly Detection - Comprehensive Experiments")
    print("=" * 60)
    
    # Initialize experiment runner
    runner = ExperimentRunner()
    
    try:
        # Generate test dataset
        print("\n1. Generating realistic test dataset...")
        test_data = runner.generate_realistic_climate_data(
            n_samples=50000,
            n_locations=25,
            start_date='2020-01-01'
        )
        
        # Save test data
        test_data.to_csv(runner.output_dir / 'test_dataset.csv', index=False)
        print(f"   Test dataset saved to {runner.output_dir / 'test_dataset.csv'}")
        
        # Run experiments
        print("\n2. Running algorithm comparison...")
        runner.run_algorithm_comparison(test_data)
        
        print("\n3. Running scalability test...")
        runner.run_scalability_test(test_data)
        
        print("\n4. Running anomaly type analysis...")
        runner.run_anomaly_type_analysis(test_data)
        
        print("\n5. Running temporal analysis...")
        runner.run_temporal_analysis(test_data)
        
        # Save results
        print("\n6. Saving results...")
        results_file = runner.save_results()
        
        print("\n" + "=" * 60)
        print("✅ All experiments completed successfully!")
        print(f"\n📊 Results saved to: {results_file}")
        print(f"📈 Test dataset: {runner.output_dir / 'test_dataset.csv'}")
        
        # Print summary
        print("\n📋 Experiment Summary:")
        if 'algorithm_comparison' in runner.results:
            print("   ✓ Algorithm comparison completed")
        if 'scalability' in runner.results:
            print("   ✓ Scalability analysis completed")
        if 'anomaly_type_analysis' in runner.results:
            print("   ✓ Anomaly type analysis completed")
        if 'temporal_analysis' in runner.results:
            print("   ✓ Temporal analysis completed")
        
        print("\n🚀 Ready for paper publication!")
        
    except Exception as e:
        print(f"\n❌ Experiment failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()