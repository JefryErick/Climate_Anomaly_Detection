"""Command Line Interface for Climate Anomaly Detector.

Provides easy-to-use CLI commands for training, detection, and evaluation.
"""

import click
import sys
import pandas as pd
from pathlib import Path
from datetime import datetime

from .main import ClimateAnomalyDetectorApp
from .utils.config import Config
from .utils.logger import setup_logging, get_logger
from .models.anomaly_detection import HybridAnomalyDetector
from .evaluation.metrics import ModelEvaluator

# Setup logging
setup_logging()
logger = get_logger(__name__)


@click.group()
@click.option('--config', '-c', default='config/config.yaml', help='Configuration file path')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.pass_context
def cli(ctx, config, verbose):
    """Climate Anomaly Detection System CLI.
    
    A scalable machine learning framework for real-time climate anomaly detection.
    """
    ctx.ensure_object(dict)
    ctx.obj['config_path'] = config
    ctx.obj['verbose'] = verbose
    
    if verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load configuration
    try:
        ctx.obj['config'] = Config(config)
        logger.info(f"Loaded configuration from {config}")
    except Exception as e:
        logger.warning(f"Could not load config from {config}: {e}")
        ctx.obj['config'] = None


@cli.command()
@click.argument('input_path', type=click.Path(exists=True))
@click.argument('output_path', type=click.Path())
@click.option('--algorithm', '-a', 
              type=click.Choice(['spatial', 'temporal', 'hybrid']), 
              default='hybrid',
              help='Anomaly detection algorithm to use')
@click.option('--value-columns', '-vc', multiple=True,
              default=['temperature_2m', 'mean_sea_level_pressure', 'relative_humidity'],
              help='Climate variables to analyze')
@click.option('--timestamp-column', '-tc', default='timestamp',
              help='Timestamp column name')
@click.option('--location-columns', '-lc', multiple=True,
              default=['latitude', 'longitude'],
              help='Location columns (latitude, longitude)')
@click.option('--threshold', '-t', type=float, default=0.6,
              help='Anomaly detection threshold')
@click.pass_context
def detect(ctx, input_path, output_path, algorithm, value_columns, 
          timestamp_column, location_columns, threshold):
    """Detect anomalies in climate data.
    
    INPUT_PATH: Path to input CSV file with climate data
    OUTPUT_PATH: Path to save detection results
    """
    try:
        logger.info(f"Starting anomaly detection: {input_path} -> {output_path}")
        
        # Load data
        click.echo(f"📊 Loading data from {input_path}...")
        data = pd.read_csv(input_path)
        click.echo(f"   Loaded {len(data)} samples")
        
        # Initialize detector
        if algorithm == 'spatial':
            from .models.anomaly_detection import SpatialAnomalyDetector
            detector = SpatialAnomalyDetector(contamination=0.05)
        elif algorithm == 'temporal':
            from .models.anomaly_detection import TemporalAnomalyDetector
            detector = TemporalAnomalyDetector(contamination=0.05)
        else:  # hybrid
            detector = HybridAnomalyDetector()
        
        click.echo(f"🔍 Running {algorithm} anomaly detection...")
        
        # Run detection
        if algorithm in ['spatial', 'hybrid']:
            results = detector.detect_anomalies(
                data,
                value_columns=list(value_columns),
                timestamp_column=timestamp_column,
                location_columns=list(location_columns)
            )
        else:  # temporal
            results = detector.detect_anomalies(
                data,
                value_columns=list(value_columns),
                timestamp_column=timestamp_column
            )
        
        # Apply threshold
        score_column = 'combined_anomaly_score' if algorithm == 'hybrid' else 'anomaly_score'
        results['is_anomaly_final'] = results[score_column] > threshold
        
        # Save results
        results.to_csv(output_path, index=False)
        
        # Print summary
        anomaly_count = results['is_anomaly_final'].sum()
        anomaly_rate = anomaly_count / len(results)
        
        click.echo(f"\n✅ Detection completed successfully!")
        click.echo(f"   📈 Anomalies detected: {anomaly_count} ({anomaly_rate:.2%})")
        click.echo(f"   💾 Results saved to: {output_path}")
        
    except Exception as e:
        click.echo(f"❌ Detection failed: {e}", err=True)
        logger.error(f"Detection error: {e}", exc_info=True)
        sys.exit(1)


@cli.command()
@click.argument('data_path', type=click.Path(exists=True))
@click.option('--predictions-path', '-p', type=click.Path(exists=True),
              help='Path to predictions CSV (if separate from data)')
@click.option('--true-column', default='is_anomaly',
              help='Column name for true anomaly labels')
@click.option('--pred-column', default='is_anomaly_predicted',
              help='Column name for predicted anomaly labels')
@click.option('--score-column', default='anomaly_score',
              help='Column name for anomaly scores')
@click.option('--output', '-o', type=click.Path(),
              help='Output path for evaluation report')
@click.pass_context
def evaluate(ctx, data_path, predictions_path, true_column, pred_column, score_column, output):
    """Evaluate anomaly detection performance.
    
    DATA_PATH: Path to CSV file with true anomaly labels
    """
    try:
        logger.info(f"Starting evaluation: {data_path}")
        
        # Load data
        click.echo(f"📊 Loading data from {data_path}...")
        data = pd.read_csv(data_path)
        
        if predictions_path:
            click.echo(f"📊 Loading predictions from {predictions_path}...")
            predictions = pd.read_csv(predictions_path)
            # Merge data and predictions
            if len(data) == len(predictions):
                for col in [pred_column, score_column]:
                    if col in predictions.columns:
                        data[col] = predictions[col]
            else:
                click.echo("❌ Data and predictions have different lengths", err=True)
                sys.exit(1)
        
        # Check required columns
        required_cols = [true_column, pred_column, score_column]
        missing_cols = [col for col in required_cols if col not in data.columns]
        
        if missing_cols:
            click.echo(f"❌ Missing columns: {missing_cols}", err=True)
            click.echo(f"Available columns: {list(data.columns)}")
            sys.exit(1)
        
        # Run evaluation
        click.echo(f"📈 Evaluating performance...")
        
        evaluator = ModelEvaluator()
        
        y_true = data[true_column].values
        y_pred = data[pred_column].values
        y_scores = data[score_column].values
        
        results = evaluator.evaluate_model(y_true, y_pred, y_scores)
        
        # Print results
        click.echo(f"\n📊 Evaluation Results:")
        click.echo(f"   🎯 Precision: {results.precision:.3f}")
        click.echo(f"   🔍 Recall: {results.recall:.3f}")
        click.echo(f"   ⚖️  F1-Score: {results.f1_score:.3f}")
        click.echo(f"   📈 AUC-ROC: {results.auc_roc:.3f}")
        click.echo(f"   ✅ Accuracy: {results.accuracy:.3f}")
        
        # Additional statistics
        total_samples = len(data)
        true_anomalies = y_true.sum()
        pred_anomalies = y_pred.sum()
        
        click.echo(f"\n📋 Dataset Statistics:")
        click.echo(f"   📊 Total samples: {total_samples}")
        click.echo(f"   🚨 True anomalies: {true_anomalies} ({true_anomalies/total_samples:.2%})")
        click.echo(f"   🔍 Predicted anomalies: {pred_anomalies} ({pred_anomalies/total_samples:.2%})")
        
        # Save detailed report if requested
        if output:
            report = {
                'evaluation_timestamp': datetime.now().isoformat(),
                'data_path': str(data_path),
                'predictions_path': str(predictions_path) if predictions_path else None,
                'metrics': {
                    'precision': float(results.precision),
                    'recall': float(results.recall),
                    'f1_score': float(results.f1_score),
                    'auc_roc': float(results.auc_roc),
                    'accuracy': float(results.accuracy)
                },
                'statistics': {
                    'total_samples': int(total_samples),
                    'true_anomalies': int(true_anomalies),
                    'predicted_anomalies': int(pred_anomalies),
                    'true_anomaly_rate': float(true_anomalies/total_samples),
                    'predicted_anomaly_rate': float(pred_anomalies/total_samples)
                }
            }
            
            import json
            with open(output, 'w') as f:
                json.dump(report, f, indent=2)
            
            click.echo(f"\n💾 Detailed report saved to: {output}")
        
    except Exception as e:
        click.echo(f"❌ Evaluation failed: {e}", err=True)
        logger.error(f"Evaluation error: {e}", exc_info=True)
        sys.exit(1)


@cli.command()
@click.argument('input_path', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='experiments/results',
              help='Output directory for benchmark results')
@click.option('--algorithms', '-a', multiple=True,
              default=['spatial', 'temporal', 'hybrid'],
              help='Algorithms to benchmark')
@click.option('--data-sizes', '-s', multiple=True, type=int,
              default=[1000, 5000, 10000],
              help='Data sizes to test')
@click.pass_context
def benchmark(ctx, input_path, output_dir, algorithms, data_sizes):
    """Run performance benchmarks.
    
    INPUT_PATH: Path to CSV file with climate data for benchmarking
    """
    try:
        logger.info(f"Starting benchmark: {input_path}")
        
        # Initialize application
        app = ClimateAnomalyDetectorApp()
        app.setup_components()
        
        click.echo(f"🏃 Running performance benchmarks...")
        click.echo(f"   📊 Data source: {input_path}")
        click.echo(f"   🔧 Algorithms: {', '.join(algorithms)}")
        click.echo(f"   📏 Data sizes: {', '.join(map(str, data_sizes))}")
        
        # Run benchmark
        results = app.run_benchmark(
            data_path=input_path,
            algorithms=list(algorithms),
            data_sizes=list(data_sizes),
            output_dir=output_dir
        )
        
        click.echo(f"\n✅ Benchmark completed successfully!")
        click.echo(f"   📁 Results saved to: {output_dir}")
        
        # Print summary
        if results:
            click.echo(f"\n📊 Performance Summary:")
            for alg in algorithms:
                if alg in results:
                    alg_results = results[alg]
                    avg_time = sum(r.get('processing_time', 0) for r in alg_results.values()) / len(alg_results)
                    click.echo(f"   {alg}: avg {avg_time:.2f}s")
        
    except Exception as e:
        click.echo(f"❌ Benchmark failed: {e}", err=True)
        logger.error(f"Benchmark error: {e}", exc_info=True)
        sys.exit(1)


@cli.command()
@click.option('--host', default='localhost', help='Host to bind the server')
@click.option('--port', default=8000, type=int, help='Port to bind the server')
@click.option('--reload', is_flag=True, help='Enable auto-reload for development')
@click.pass_context
def serve(ctx, host, port, reload):
    """Start the web API server."""
    try:
        click.echo(f"🌐 Starting Climate Anomaly Detection API server...")
        click.echo(f"   🔗 URL: http://{host}:{port}")
        
        # Import and start the API server
        try:
            import uvicorn
            from .api import app as api_app
            
            uvicorn.run(
                "climate_anomaly_detector.api:app",
                host=host,
                port=port,
                reload=reload
            )
            
        except ImportError:
            click.echo("❌ FastAPI/Uvicorn not installed. Install with: pip install fastapi uvicorn", err=True)
            sys.exit(1)
        
    except Exception as e:
        click.echo(f"❌ Server failed to start: {e}", err=True)
        logger.error(f"Server error: {e}", exc_info=True)
        sys.exit(1)


@cli.command()
@click.pass_context
def info(ctx):
    """Show system information and configuration."""
    click.echo("🌍 Climate Anomaly Detection System")
    click.echo("=" * 40)
    
    # System info
    click.echo(f"\n🖥️  System Information:")
    click.echo(f"   Python: {sys.version.split()[0]}")
    click.echo(f"   Platform: {sys.platform}")
    click.echo(f"   Working directory: {Path.cwd()}")
    
    # Configuration
    config = ctx.obj.get('config')
    if config:
        click.echo(f"\n⚙️  Configuration:")
        click.echo(f"   Config file: {ctx.obj['config_path']}")
        click.echo(f"   Sections: {', '.join(config.config.keys())}")
    else:
        click.echo(f"\n⚠️  No configuration loaded")
    
    # Dependencies
    click.echo(f"\n📦 Key Dependencies:")
    dependencies = [
        'numpy', 'pandas', 'scikit-learn', 'tensorflow',
        'matplotlib', 'seaborn', 'xarray', 'pyspark'
    ]
    
    for dep in dependencies:
        try:
            module = __import__(dep)
            version = getattr(module, '__version__', 'unknown')
            click.echo(f"   ✅ {dep}: {version}")
        except ImportError:
            click.echo(f"   ❌ {dep}: not installed")


if __name__ == '__main__':
    cli()