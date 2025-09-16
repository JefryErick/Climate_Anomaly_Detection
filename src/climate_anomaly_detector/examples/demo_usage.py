"""Demo script showing usage of ClimateAnomalyDetector.

This script demonstrates various usage patterns and generates sample data
for testing the climate anomaly detection system.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from climate_anomaly_detector.main import ClimateAnomalyDetectorApp
from climate_anomaly_detector.utils.config import Config
from climate_anomaly_detector.data_processing.ingestion import DataIngestionPipeline
from climate_anomaly_detector.models.anomaly_detection import HybridAnomalyDetector
from climate_anomaly_detector.evaluation.metrics import ModelEvaluator


def generate_sample_climate_data(n_samples: int = 10000, 
                               n_locations: int = 10,
                               anomaly_rate: float = 0.05) -> pd.DataFrame:
    """Generate synthetic climate data with anomalies.
    
    Args:
        n_samples: Number of data points to generate.
        n_locations: Number of different locations.
        anomaly_rate: Fraction of data points that should be anomalies.
        
    Returns:
        DataFrame with synthetic climate data.
    """
    print(f"Generating {n_samples} synthetic climate data points...")
    
    # Generate time series
    start_date = datetime(2020, 1, 1)
    dates = [start_date + timedelta(hours=i) for i in range(n_samples)]
    
    # Generate locations (grid pattern)
    locations = []
    for i in range(n_locations):
        lat = 30 + (i % 5) * 10  # 30 to 70 degrees
        lon = -120 + (i // 5) * 20  # -120 to -80 degrees
        locations.append((lat, lon))
    
    data = []
    
    for i, timestamp in enumerate(dates):
        # Select random location
        lat, lon = locations[i % n_locations]
        
        # Generate seasonal patterns
        day_of_year = timestamp.timetuple().tm_yday
        seasonal_temp = 15 + 10 * np.sin(2 * np.pi * day_of_year / 365.25)
        
        # Generate diurnal patterns
        hour_of_day = timestamp.hour
        diurnal_temp = 5 * np.sin(2 * np.pi * hour_of_day / 24)
        
        # Base climate values with noise
        temperature = seasonal_temp + diurnal_temp + np.random.normal(0, 2)
        pressure = 1013.25 + np.random.normal(0, 10)
        humidity = 50 + 30 * np.random.random()
        wind_speed = 5 + 10 * np.random.exponential(0.5)
        precipitation = max(0, np.random.exponential(1))
        
        # Inject anomalies
        is_anomaly = np.random.random() < anomaly_rate
        if is_anomaly:
            # Create different types of anomalies
            anomaly_type = np.random.choice(['temperature', 'pressure', 'combined'])
            
            if anomaly_type == 'temperature':
                temperature += np.random.choice([-20, 20])  # Extreme temperature
            elif anomaly_type == 'pressure':
                pressure += np.random.choice([-50, 50])  # Extreme pressure
            else:  # combined
                temperature += np.random.choice([-15, 15])
                pressure += np.random.choice([-30, 30])
                wind_speed += 20  # High wind
        
        data.append({
            'timestamp': timestamp,
            'latitude': lat,
            'longitude': lon,
            'temperature': temperature,
            'pressure': pressure,
            'humidity': humidity,
            'wind_speed': wind_speed,
            'precipitation': precipitation,
            'is_anomaly': is_anomaly
        })
    
    df = pd.DataFrame(data)
    print(f"Generated data: {len(df)} records, {df['is_anomaly'].sum()} anomalies ({df['is_anomaly'].mean():.2%})")
    
    return df


def demo_basic_usage():
    """Demonstrate basic usage of the anomaly detector."""
    print("\n=== Demo: Basic Usage ===")
    
    # Generate sample data
    data = generate_sample_climate_data(n_samples=1000, anomaly_rate=0.1)
    
    # Initialize detector
    detector = HybridAnomalyDetector()
    
    # Detect anomalies
    print("Running anomaly detection...")
    results = detector.detect_anomalies(
        data,
        value_columns=['temperature', 'pressure', 'humidity', 'wind_speed'],
        timestamp_column='timestamp',
        location_columns=['latitude', 'longitude']
    )
    
    # Analyze results
    predicted_anomalies = results['is_anomaly_predicted'].sum()
    actual_anomalies = data['is_anomaly'].sum()
    
    print(f"Actual anomalies: {actual_anomalies}")
    print(f"Predicted anomalies: {predicted_anomalies}")
    print(f"Average anomaly score: {results['combined_anomaly_score'].mean():.3f}")
    
    return results


def demo_evaluation():
    """Demonstrate model evaluation."""
    print("\n=== Demo: Model Evaluation ===")
    
    # Generate test data
    test_data = generate_sample_climate_data(n_samples=2000, anomaly_rate=0.08)
    
    # Initialize components
    detector = HybridAnomalyDetector()
    evaluator = ModelEvaluator()
    
    # Detect anomalies
    print("Running anomaly detection for evaluation...")
    results = detector.detect_anomalies(
        test_data,
        value_columns=['temperature', 'pressure', 'humidity'],
        timestamp_column='timestamp',
        location_columns=['latitude', 'longitude']
    )
    
    # Evaluate performance
    y_true = test_data['is_anomaly'].values
    y_pred = results['is_anomaly_predicted'].values
    y_scores = results['combined_anomaly_score'].values
    
    evaluation_results = evaluator.evaluate_model(y_true, y_pred, y_scores)
    
    print(f"Evaluation Results:")
    print(f"  Precision: {evaluation_results.precision:.3f}")
    print(f"  Recall: {evaluation_results.recall:.3f}")
    print(f"  F1-Score: {evaluation_results.f1_score:.3f}")
    print(f"  AUC-ROC: {evaluation_results.auc_roc:.3f}")
    print(f"  Accuracy: {evaluation_results.accuracy:.3f}")
    
    return evaluation_results


def demo_data_pipeline():
    """Demonstrate the complete data processing pipeline."""
    print("\n=== Demo: Data Processing Pipeline ===")
    
    # Create sample data files
    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    
    # Generate and save training data
    train_data = generate_sample_climate_data(n_samples=5000, anomaly_rate=0.06)
    train_file = data_dir / 'train_data.csv'
    train_data.to_csv(train_file, index=False)
    print(f"Saved training data to {train_file}")
    
    # Generate and save test data
    test_data = generate_sample_climate_data(n_samples=1000, anomaly_rate=0.08)
    test_file = data_dir / 'test_data.csv'
    test_data.to_csv(test_file, index=False)
    print(f"Saved test data to {test_file}")
    
    # Initialize application
    app = ClimateAnomalyDetectorApp()
    app.setup_components()
    
    # Run batch detection
    results_file = data_dir / 'results.csv'
    print(f"Running batch detection: {test_file} -> {results_file}")
    
    stats = app.run_batch_detection(
        input_path=str(test_file),
        output_path=str(results_file),
        value_columns=['temperature', 'pressure', 'humidity', 'wind_speed'],
        timestamp_column='timestamp',
        location_columns=['latitude', 'longitude']
    )
    
    print(f"Batch processing completed:")
    print(f"  Processing time: {stats['processing_time']:.2f} seconds")
    print(f"  Total records: {stats['total_records']}")
    print(f"  Anomalies found: {stats['anomaly_count']}")
    print(f"  Anomaly rate: {stats['anomaly_rate']:.2%}")
    
    return stats


def demo_streaming_simulation():
    """Demonstrate streaming detection with simulated data."""
    print("\n=== Demo: Streaming Detection (Simulation) ===")
    
    try:
        from climate_anomaly_detector.distributed.streaming import StreamingAnomalyDetector
        
        # Configure streaming detector
        config = {
            'batch_size': 5,
            'processing_interval': 2.0,
            'anomaly_threshold': 0.6
        }
        
        with StreamingAnomalyDetector(config) as detector:
            # Add simulated data source
            source_config = {
                'interval': 1.0,  # Generate data every second
                'locations': [
                    {'lat': 40.7128, 'lon': -74.0060},  # New York
                    {'lat': 51.5074, 'lon': -0.1278},   # London
                ]
            }
            detector.add_data_source('simulated', source_config)
            
            print("Running streaming detection for 30 seconds...")
            
            import time
            start_time = time.time()
            while time.time() - start_time < 30:
                time.sleep(5)
                stats = detector.get_statistics()
                print(f"  Processed: {stats['processed_count']}, "
                      f"Anomalies: {stats['anomaly_count']}, "
                      f"Rate: {stats['processing_rate']:.1f}/sec")
            
            final_stats = detector.get_statistics()
            print(f"\nStreaming completed:")
            print(f"  Total processed: {final_stats['processed_count']}")
            print(f"  Total anomalies: {final_stats['anomaly_count']}")
            print(f"  Anomaly rate: {final_stats['anomaly_rate']:.2%}")
            
            return final_stats
            
    except ImportError:
        print("Streaming components not available. Skipping streaming demo.")
        return None


def demo_configuration():
    """Demonstrate configuration management."""
    print("\n=== Demo: Configuration Management ===")
    
    # Create sample configuration
    config_data = {
        'data': {
            'ingestion': {
                'batch_size': 1000,
                'parallel_workers': 4
            },
            'preprocessing': {
                'normalize': True,
                'handle_missing': 'interpolate'
            }
        },
        'model': {
            'spatial': {
                'algorithm': 'isolation_forest',
                'contamination': 0.1
            },
            'temporal': {
                'sequence_length': 24,
                'lstm_units': 50
            },
            'ensemble': {
                'spatial_weight': 0.6,
                'temporal_weight': 0.4
            }
        },
        'evaluation': {
            'cross_validation_folds': 5,
            'test_size': 0.2
        },
        'alerts': {
            'enabled': True,
            'threshold': 0.8,
            'channels': ['email', 'webhook']
        }
    }
    
    # Save configuration
    config_file = Path('config') / 'demo_config.yaml'
    config_file.parent.mkdir(exist_ok=True)
    
    import yaml
    with open(config_file, 'w') as f:
        yaml.dump(config_data, f, default_flow_style=False)
    
    print(f"Created configuration file: {config_file}")
    
    # Load and use configuration
    config = Config(str(config_file))
    print(f"Loaded configuration with {len(config.config)} sections")
    
    # Show some configuration values
    print(f"Spatial algorithm: {config.get('model.spatial.algorithm')}")
    print(f"Temporal LSTM units: {config.get('model.temporal.lstm_units')}")
    print(f"Alert threshold: {config.get('alerts.threshold')}")
    
    return config


def main():
    """Run all demos."""
    print("Climate Anomaly Detector - Demo Script")
    print("=" * 50)
    
    try:
        # Run demos
        demo_configuration()
        demo_basic_usage()
        demo_evaluation()
        demo_data_pipeline()
        demo_streaming_simulation()
        
        print("\n=== All Demos Completed Successfully ===")
        print("\nNext steps:")
        print("1. Explore the generated data files in the 'data/' directory")
        print("2. Modify the configuration in 'config/demo_config.yaml'")
        print("3. Try running the main application with different parameters")
        print("4. Implement custom data sources or anomaly detection algorithms")
        
    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()