"""Main execution module for ClimateAnomalyDetector.

This module provides the main entry point and orchestration for the
climate anomaly detection system.
"""

import argparse
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

import pandas as pd
import numpy as np

# Importaciones para generación de figuras científicas
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("⚠️ matplotlib/seaborn no disponibles. Las figuras no se generarán.")

# Importación para barra de progreso
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("⚠️ tqdm no disponible. Las barras de progreso estarán deshabilitadas.")

from .utils.config import Config, get_config
from .utils.logger import setup_logging, get_logger
from .data_processing.ingestion import DataIngestionPipeline
from .data_processing.preprocessing import DataPreprocessor
from .models.anomaly_detection import HybridAnomalyDetector
from .evaluation.metrics import ModelEvaluator, BenchmarkSuite
from .alerts.alert_system import AlertSystem

try:
    from .distributed.spark_processor import DistributedAnomalyDetector
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False

try:
    from .distributed.streaming import StreamingAnomalyDetector
    STREAMING_AVAILABLE = True
except ImportError:
    STREAMING_AVAILABLE = False


class ClimateAnomalyDetectorApp:
    """Main application class for climate anomaly detection."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the application.
        
        Args:
            config_path: Path to configuration file.
        """
        # Load configuration
        if config_path:
            self.config = Config(config_path)
        else:
            self.config = get_config()
        
        # Setup logging
        setup_logging()
        self.logger = get_logger("cad.main")
        
        # Initialize components
        self.ingestion_pipeline = None
        self.preprocessing_pipeline = None
        self.anomaly_detector = None
        self.evaluator = None
        self.alert_system = None
        
        self.logger.info("ClimateAnomalyDetector initialized")
    
    def setup_components(self) -> None:
        """Setup all system components."""
        self.logger.info("Setting up system components")
        
        # Data ingestion
        ingestion_config = self.config.get('data', {}).get('ingestion', {})
        self.ingestion_pipeline = DataIngestionPipeline(ingestion_config)
        
        # Add CSV data source for demo
        from .data_processing.ingestion import CSVDataSource
        csv_source = CSVDataSource(
            source_id="demo_csv",
            config={"file_path": "data/raw/WB_CCKP.csv"}
        )
        self.ingestion_pipeline.sources["demo_csv"] = csv_source
        
        # Data preprocessing
        preprocessing_config = self.config.get('data', {}).get('preprocessing', {})
        self.preprocessing_pipeline = DataPreprocessor(preprocessing_config)
        
        # Anomaly detection
        model_config = self.config.get('model', {})
        hybrid_config = {
            'spatial_config': model_config.get('spatial', {}),
            'temporal_config': model_config.get('temporal', {}),
            'ensemble_config': model_config.get('ensemble', {})
        }
        self.anomaly_detector = HybridAnomalyDetector(
            detector_id="hybrid",
            config=hybrid_config
        )
        
        # Evaluation
        eval_config = self.config.get('evaluation', {})
        self.evaluator = ModelEvaluator(eval_config)
        
        # Alert system
        alert_config = self.config.get('alerts', {})
        self.alert_system = AlertSystem(alert_config)
        
        self.logger.info("All components setup completed")
    
    def run_batch_detection(self, input_path: str, output_path: str,
                          **kwargs) -> Dict[str, Any]:
        """Run batch anomaly detection.
        
        Args:
            input_path: Input data path.
            output_path: Output results path.
            **kwargs: Additional parameters.
            
        Returns:
            Processing results.
        """
        self.logger.info(f"Starting batch detection: {input_path} -> {output_path}")
        
        start_time = time.time()
        
        try:
            # Progress tracking
            if TQDM_AVAILABLE:
                progress = tqdm(total=5, desc="🔍 Procesando datos", unit="etapa")
            
            # Load and preprocess data
            self.logger.info("Loading and preprocessing data")
            if TQDM_AVAILABLE:
                progress.set_description("📂 Cargando datos")
            
            # Load data directly from input path
            import pandas as pd
            raw_data = pd.read_csv(input_path)
            
            if TQDM_AVAILABLE:
                progress.update(1)
                progress.set_description("🔧 Preprocesando datos")
            
            # Preprocess data
            processed_data = self.preprocessing_pipeline.preprocess(raw_data)
            
            if TQDM_AVAILABLE:
                progress.update(1)
                progress.set_description("🤖 Entrenando detector")
            
            # Train and detect anomalies
            self.logger.info("Training anomaly detector")
            self.anomaly_detector.fit(processed_data)
            
            if TQDM_AVAILABLE:
                progress.update(1)
                progress.set_description("🔍 Detectando anomalías")
            
            self.logger.info("Detecting anomalies")
            results = self.anomaly_detector.detect(
                processed_data,
                value_columns=kwargs.get('value_columns', ['temperature', 'pressure']),
                timestamp_column=kwargs.get('timestamp_column', 'timestamp'),
                location_columns=kwargs.get('location_columns', ['latitude', 'longitude'])
            )
            
            if TQDM_AVAILABLE:
                progress.update(1)
                progress.set_description("📊 Procesando resultados")
            
            # Create is_anomaly column based on anomaly scores
            if 'hybrid_anomaly_score' in results.columns:
                # Use hybrid score if available
                threshold = results['hybrid_anomaly_score'].quantile(0.95)  # Top 5% as anomalies
                results['is_anomaly'] = results['hybrid_anomaly_score'] > threshold
            elif 'spatial_anomaly_score' in results.columns:
                # Use spatial score as fallback
                threshold = results['spatial_anomaly_score'].quantile(0.95)
                results['is_anomaly'] = results['spatial_anomaly_score'] > threshold
            else:
                # Default: no anomalies detected
                results['is_anomaly'] = False
            
            if TQDM_AVAILABLE:
                progress.update(1)
                progress.set_description("💾 Guardando resultados")
            
            # Save results
            self.logger.info(f"Saving results to {output_path}")
            results.to_csv(output_path, index=False)
            
            if TQDM_AVAILABLE:
                progress.set_description("✅ Completado")
                progress.close()
            
            # Generate statistics
            processing_time = time.time() - start_time
            anomaly_count = len(results[results['is_anomaly'] == True])
            total_count = len(results)
            
            stats = {
                'processing_time': processing_time,
                'total_records': total_count,
                'anomaly_count': anomaly_count,
                'anomaly_rate': anomaly_count / total_count if total_count > 0 else 0,
                'output_path': output_path,
                'timestamp': datetime.now().isoformat()
            }
            
            # Send summary alert if configured
            if self.config.get('alerts', {}).get('send_summary', False):
                self._send_summary_alert(stats)
            
            self.logger.info(
                f"Batch detection completed: {anomaly_count}/{total_count} anomalies "
                f"({stats['anomaly_rate']:.2%}) in {processing_time:.2f}s"
            )
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error in batch detection: {e}")
            raise
    
    def run_distributed_detection(self, input_path: str, output_path: str,
                                **kwargs) -> Dict[str, Any]:
        """Run distributed anomaly detection using Spark.
        
        Args:
            input_path: Input data path.
            output_path: Output results path.
            **kwargs: Additional parameters.
            
        Returns:
            Processing results.
        """
        if not SPARK_AVAILABLE:
            raise ImportError("Spark is not available for distributed processing")
        
        self.logger.info(f"Starting distributed detection: {input_path} -> {output_path}")
        
        distributed_config = self.config.get('distributed', {})
        
        with DistributedAnomalyDetector(distributed_config) as detector:
            return detector.detect_anomalies(
                input_path=input_path,
                output_path=output_path,
                value_cols=kwargs.get('value_columns', ['temperature', 'pressure']),
                timestamp_col=kwargs.get('timestamp_column', 'timestamp'),
                location_cols=kwargs.get('location_columns', ['latitude', 'longitude']),
                **kwargs
            )
    
    def run_streaming_detection(self, duration: Optional[float] = None,
                              **kwargs) -> Dict[str, Any]:
        """Run streaming anomaly detection.
        
        Args:
            duration: Duration to run (seconds). If None, runs indefinitely.
            **kwargs: Additional parameters.
            
        Returns:
            Processing statistics.
        """
        if not STREAMING_AVAILABLE:
            raise ImportError("Streaming is not available")
        
        self.logger.info("Starting streaming detection")
        
        streaming_config = self.config.get('streaming', {})
        
        with StreamingAnomalyDetector(streaming_config) as detector:
            # Add configured data sources
            sources = streaming_config.get('sources', [])
            for source_config in sources:
                source_type = source_config.get('type', 'simulated')
                detector.add_data_source(source_type, source_config)
            
            # Run for specified duration
            if duration:
                time.sleep(duration)
            else:
                try:
                    self.logger.info("Streaming detection running. Press Ctrl+C to stop.")
                    while True:
                        time.sleep(1)
                        
                        # Print periodic statistics
                        if int(time.time()) % 30 == 0:  # Every 30 seconds
                            stats = detector.get_statistics()
                            self.logger.info(
                                f"Processed: {stats['processed_count']}, "
                                f"Anomalies: {stats['anomaly_count']}, "
                                f"Rate: {stats['processing_rate']:.2f} records/sec"
                            )
                            
                except KeyboardInterrupt:
                    self.logger.info("Streaming detection stopped by user")
            
            return detector.get_statistics()
    
    def run_evaluation(self, test_data_path: str, ground_truth_path: str,
                      **kwargs) -> Dict[str, Any]:
        """Run model evaluation.
        
        Args:
            test_data_path: Path to test data.
            ground_truth_path: Path to ground truth labels.
            **kwargs: Additional parameters.
            
        Returns:
            Evaluation results.
        """
        self.logger.info(f"Starting evaluation: {test_data_path}")
        
        # Load test data
        test_data = pd.read_csv(test_data_path)
        ground_truth = pd.read_csv(ground_truth_path)
        
        # Detect anomalies
        results = self.anomaly_detector.detect(
            test_data,
            value_columns=kwargs.get('value_columns', ['temperature', 'pressure']),
            timestamp_column=kwargs.get('timestamp_column', 'timestamp'),
            location_columns=kwargs.get('location_columns', ['latitude', 'longitude'])
        )
        
        # Evaluate against ground truth
        y_true = ground_truth['is_anomaly'].values
        y_pred = results['is_anomaly'].values
        y_scores = results['combined_anomaly_score'].values
        
        evaluation_results = self.evaluator.evaluate_model(
            y_true, y_pred, y_scores
        )
        
        self.logger.info(f"Evaluation completed: F1={evaluation_results.f1_score:.3f}")
        
        return evaluation_results.to_dict()
    
    def run_benchmark(self, benchmark_config: Dict[str, Any]) -> Dict[str, Any]:
        """Run comprehensive benchmark.
        
        Args:
            benchmark_config: Benchmark configuration.
            
        Returns:
            Benchmark results.
        """
        self.logger.info("Starting benchmark suite")
        
        benchmark_suite = BenchmarkSuite()
        
        # Add datasets
        for dataset_config in benchmark_config.get('datasets', []):
            benchmark_suite.add_dataset(
                name=dataset_config['name'],
                data_path=dataset_config['data_path'],
                ground_truth_path=dataset_config['ground_truth_path'],
                metadata=dataset_config.get('metadata', {})
            )
        
        # Add models
        models = {
            'hybrid': self.anomaly_detector,
            # Add other models as needed
        }
        
        for model_name, model in models.items():
            benchmark_suite.add_model(model_name, model)
        
        # Run benchmark
        results = benchmark_suite.run_benchmark(
            value_columns=benchmark_config.get('value_columns', ['temperature', 'pressure']),
            timestamp_column=benchmark_config.get('timestamp_column', 'timestamp'),
            location_columns=benchmark_config.get('location_columns', ['latitude', 'longitude'])
        )
        
        self.logger.info("Benchmark completed")
        
        return results
    
    def _send_summary_alert(self, stats: Dict[str, Any]) -> None:
        """Send summary alert.
        
        Args:
            stats: Processing statistics.
        """
        try:
            alert_data = {
                'type': 'processing_summary',
                'severity': 'info',
                'timestamp': stats['timestamp'],
                'statistics': stats
            }
            
            # This would send through the alert system
            # self.alert_system.send_alert(alert_data)
            
        except Exception as e:
            self.logger.error(f"Error sending summary alert: {e}")


def create_parser() -> argparse.ArgumentParser:
    """Create command line argument parser.
    
    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Climate Anomaly Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Batch processing
  python -m climate_anomaly_detector.main batch --input data.csv --output results.csv
  
  # Distributed processing
  python -m climate_anomaly_detector.main distributed --input data/ --output results/
  
  # Streaming detection
  python -m climate_anomaly_detector.main streaming --duration 3600
  
  # Model evaluation
  python -m climate_anomaly_detector.main evaluate --test-data test.csv --ground-truth labels.csv
        """
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Batch processing
    batch_parser = subparsers.add_parser('batch', help='Run batch anomaly detection')
    batch_parser.add_argument('--input', '-i', required=True, help='Input data path')
    batch_parser.add_argument('--output', '-o', required=True, help='Output results path')
    batch_parser.add_argument('--source-type', default='csv', help='Input data type')
    batch_parser.add_argument('--value-columns', nargs='+', 
                             default=['temperature', 'pressure'], help='Value columns')
    batch_parser.add_argument('--timestamp-column', default='timestamp', 
                             help='Timestamp column')
    batch_parser.add_argument('--location-columns', nargs='+', 
                             default=['latitude', 'longitude'], help='Location columns')
    
    # Distributed processing
    if SPARK_AVAILABLE:
        dist_parser = subparsers.add_parser('distributed', 
                                           help='Run distributed anomaly detection')
        dist_parser.add_argument('--input', '-i', required=True, help='Input data path')
        dist_parser.add_argument('--output', '-o', required=True, help='Output results path')
        dist_parser.add_argument('--input-format', default='parquet', help='Input format')
        dist_parser.add_argument('--output-format', default='parquet', help='Output format')
        dist_parser.add_argument('--value-columns', nargs='+', 
                                default=['temperature', 'pressure'], help='Value columns')
        dist_parser.add_argument('--timestamp-column', default='timestamp', 
                                help='Timestamp column')
        dist_parser.add_argument('--location-columns', nargs='+', 
                                default=['latitude', 'longitude'], help='Location columns')
    
    # Streaming detection
    if STREAMING_AVAILABLE:
        stream_parser = subparsers.add_parser('streaming', 
                                            help='Run streaming anomaly detection')
        stream_parser.add_argument('--duration', type=float, 
                                  help='Duration to run (seconds)')
    
    # Evaluation
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model performance')
    eval_parser.add_argument('--test-data', required=True, help='Test data path')
    eval_parser.add_argument('--ground-truth', required=True, help='Ground truth labels path')
    eval_parser.add_argument('--value-columns', nargs='+', 
                            default=['temperature', 'pressure'], help='Value columns')
    eval_parser.add_argument('--timestamp-column', default='timestamp', 
                            help='Timestamp column')
    eval_parser.add_argument('--location-columns', nargs='+', 
                            default=['latitude', 'longitude'], help='Location columns')
    
    # Benchmark
    benchmark_parser = subparsers.add_parser('benchmark', help='Run benchmark suite')
    benchmark_parser.add_argument('--benchmark-config', required=True, 
                                 help='Benchmark configuration file')
    
    return parser


def generate_scientific_figures(results_path: str) -> bool:
    """Generate scientific figures based on the results.
    
    Args:
        results_path: Path to the results CSV file.
        
    Returns:
        True if figures were generated successfully, False otherwise.
    """
    if not PLOTTING_AVAILABLE:
        print("⚠️ matplotlib/seaborn no están disponibles. Instala con: pip install matplotlib seaborn")
        return False
        
    try:
        # Progress tracking for figure generation
        if TQDM_AVAILABLE:
            fig_progress = tqdm(total=4, desc="📊 Generando figuras", unit="figura")
        
        # Configure style for publication
        plt.style.use('default')
        sns.set_palette("husl")
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.labelsize'] = 14
        plt.rcParams['axes.titlesize'] = 16
        
        # Create figures directory
        figures_dir = Path('docs/figures')
        figures_dir.mkdir(parents=True, exist_ok=True)
        
        # Load results
        df = pd.read_csv(results_path)
        print(f"📊 Generating scientific figures based on {len(df)} records...")
        
        if TQDM_AVAILABLE:
            fig_progress.set_description("📈 Distribución de anomalías")
        
        # Figure 1: Anomaly distribution
        if 'is_anomaly' in df.columns:
            anomaly_counts = df['is_anomaly'].value_counts()
            
            plt.figure(figsize=(8, 6))
            bars = plt.bar(['Normal', 'Anomaly'], anomaly_counts.values, 
                          color=['skyblue', 'coral'])
            plt.ylabel('Number of Records')
            plt.title('Distribution of Normal vs Anomalous Records')
            plt.grid(axis='y', alpha=0.3)
            
            for bar, value in zip(bars, anomaly_counts.values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                        str(value), ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(figures_dir / 'anomaly_distribution.png', format='png', dpi=300, bbox_inches='tight')
            plt.close()
            print("✅ Anomaly distribution figure generated")
            
            if TQDM_AVAILABLE:
                fig_progress.update(1)
                fig_progress.set_description("📊 Análisis de puntuaciones")
        
        # Figure 2: Score analysis
        score_columns = [col for col in df.columns if 'score' in col.lower()]
        if score_columns:
            fig, axes = plt.subplots(1, len(score_columns), figsize=(6*len(score_columns), 6))
            if len(score_columns) == 1:
                axes = [axes]
            
            for i, score_col in enumerate(score_columns):
                axes[i].hist(df[score_col], bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
                axes[i].axvline(df[score_col].mean(), color='red', linestyle='--', 
                               label=f'Mean: {df[score_col].mean():.3f}')
                axes[i].set_xlabel(score_col)
                axes[i].set_ylabel('Frequency')
                axes[i].set_title(f'Distribution of {score_col}')
                axes[i].legend()
                axes[i].grid(alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(figures_dir / 'score_analysis.png', format='png', dpi=300, bbox_inches='tight')
            plt.close()
            print("✅ Score analysis figure generated")
            
            if TQDM_AVAILABLE:
                fig_progress.update(1)
                fig_progress.set_description("🗺️ Distribución geográfica")
        
        # Figure 3: Geographic distribution (if location data available)
        if 'latitude' in df.columns and 'longitude' in df.columns:
            plt.figure(figsize=(12, 8))
            
            # Plot normal points
            normal_data = df[df['is_anomaly'] == False] if 'is_anomaly' in df.columns else df
            anomaly_data = df[df['is_anomaly'] == True] if 'is_anomaly' in df.columns else pd.DataFrame()
            
            plt.scatter(normal_data['longitude'], normal_data['latitude'], 
                       c='blue', alpha=0.6, s=20, label='Normal')
            
            if not anomaly_data.empty:
                plt.scatter(anomaly_data['longitude'], anomaly_data['latitude'], 
                           c='red', alpha=0.8, s=50, label='Anomaly', marker='^')
            
            plt.xlabel('Longitude')
            plt.ylabel('Latitude')
            plt.title('Geographic Distribution of Climate Data Points')
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(figures_dir / 'geographic_distribution.png', format='png', dpi=300, bbox_inches='tight')
            plt.close()
            print("✅ Geographic distribution figure generated")
            
            if TQDM_AVAILABLE:
                fig_progress.update(1)
                fig_progress.set_description("📈 Análisis temporal")
        
        # Figure 4: Temporal analysis (if timestamp available)
        if 'timestamp' in df.columns or 'date' in df.columns:
            time_col = 'timestamp' if 'timestamp' in df.columns else 'date'
            
            try:
                df[time_col] = pd.to_datetime(df[time_col])
                df['month'] = df[time_col].dt.month
                
                plt.figure(figsize=(10, 6))
                
                if 'is_anomaly' in df.columns:
                    monthly_anomalies = df[df['is_anomaly'] == True].groupby('month').size()
                    monthly_total = df.groupby('month').size()
                    anomaly_rate = (monthly_anomalies / monthly_total * 100).fillna(0)
                    
                    plt.bar(range(1, 13), anomaly_rate.reindex(range(1, 13), fill_value=0), 
                           color='coral', alpha=0.7)
                    plt.ylabel('Anomaly Rate (%)')
                    plt.title('Monthly Anomaly Rate Distribution')
                else:
                    monthly_counts = df.groupby('month').size()
                    plt.bar(range(1, 13), monthly_counts.reindex(range(1, 13), fill_value=0), 
                           color='skyblue', alpha=0.7)
                    plt.ylabel('Number of Records')
                    plt.title('Monthly Data Distribution')
                
                plt.xlabel('Month')
                plt.xticks(range(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                         'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
                plt.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                plt.savefig(figures_dir / 'temporal_analysis.png', format='png', dpi=300, bbox_inches='tight')
                plt.close()
                print("✅ Temporal analysis figure generated")
                
            except Exception as e:
                print(f"⚠️ Could not generate temporal analysis: {e}")
        
        if TQDM_AVAILABLE:
            fig_progress.update(1)
            fig_progress.set_description("✅ Figuras completadas")
            fig_progress.close()
        
        print(f"\n🎨 Scientific figures generated in: {figures_dir}")
        return True
        
    except Exception as e:
        print(f"⚠️ Error generating figures: {str(e)}")
        return False


def main() -> None:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    try:
        # Initialize application
        app = ClimateAnomalyDetectorApp(args.config)
        app.setup_components()
        
        # Execute command
        if args.command == 'batch':
            results = app.run_batch_detection(
                input_path=args.input,
                output_path=args.output,
                source_type=args.source_type,
                value_columns=args.value_columns,
                timestamp_column=args.timestamp_column,
                location_columns=args.location_columns
            )
            print(f"Batch processing completed: {json.dumps(results, indent=2)}")
            
            # Generate scientific figures automatically
            print("\n🎨 Generating scientific figures for publication...")
            if generate_scientific_figures(args.output):
                print("✅ Scientific figures generated successfully")
                print("📄 Figures are ready for use in scientific publications")
            else:
                print("⚠️ Some figures could not be generated, but results are available")
        
        elif args.command == 'distributed' and SPARK_AVAILABLE:
            results = app.run_distributed_detection(
                input_path=args.input,
                output_path=args.output,
                input_format=args.input_format,
                output_format=args.output_format,
                value_columns=args.value_columns,
                timestamp_column=args.timestamp_column,
                location_columns=args.location_columns
            )
            print(f"Distributed processing completed: {json.dumps(results, indent=2)}")
        
        elif args.command == 'streaming' and STREAMING_AVAILABLE:
            results = app.run_streaming_detection(duration=args.duration)
            print(f"Streaming detection completed: {json.dumps(results, indent=2)}")
        
        elif args.command == 'evaluate':
            results = app.run_evaluation(
                test_data_path=args.test_data,
                ground_truth_path=args.ground_truth,
                value_columns=args.value_columns,
                timestamp_column=args.timestamp_column,
                location_columns=args.location_columns
            )
            print(f"Evaluation completed: {json.dumps(results, indent=2)}")
        
        elif args.command == 'benchmark':
            with open(args.benchmark_config, 'r') as f:
                benchmark_config = json.load(f)
            
            results = app.run_benchmark(benchmark_config)
            print(f"Benchmark completed: {json.dumps(results, indent=2)}")
        
        else:
            print(f"Unknown or unavailable command: {args.command}")
            sys.exit(1)
    
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()