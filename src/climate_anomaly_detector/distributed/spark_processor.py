"""Distributed processing module using Apache Spark for ClimateAnomalyDetector.

This module provides scalable data processing capabilities for large-scale
climate data analysis using Apache Spark.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Any, Tuple, Callable
from datetime import datetime, timedelta
from pathlib import Path
import warnings
import json

try:
    from pyspark.sql import SparkSession, DataFrame as SparkDataFrame
    from pyspark.sql.types import (
        StructType, StructField, StringType, DoubleType, 
        IntegerType, TimestampType, ArrayType
    )
    from pyspark.sql.functions import (
        col, when, isnan, isnull, mean, stddev, min as spark_min, 
        max as spark_max, count, sum as spark_sum, window, 
        lag, lead, abs as spark_abs, sqrt, pow as spark_pow,
        udf, broadcast, collect_list, size, explode
    )
    from pyspark.ml.feature import VectorAssembler, StandardScaler
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.evaluation import ClusteringEvaluator
    from pyspark.ml import Pipeline
    from pyspark.sql.window import Window
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False
    SparkSession = None
    SparkDataFrame = None

from ..utils.logger import get_logger, log_operation
from ..utils.config import get_config


class SparkClimateProcessor:
    """Distributed climate data processor using Apache Spark."""
    
    def __init__(self, app_name: str = "ClimateAnomalyDetector",
                 config: Optional[Dict[str, Any]] = None):
        """Initialize Spark processor.
        
        Args:
            app_name: Spark application name.
            config: Configuration dictionary.
        """
        if not SPARK_AVAILABLE:
            raise ImportError(
                "PySpark is not available. Please install it with: pip install pyspark"
            )
        
        self.config = config or get_config().get('distributed', {})
        self.logger = get_logger("cad.distributed.spark")
        self.app_name = app_name
        
        # Initialize Spark session
        self.spark = self._create_spark_session()
        self.sc = self.spark.sparkContext
        
        # Cache for reusable DataFrames
        self._cached_dfs: Dict[str, SparkDataFrame] = {}
    
    def _create_spark_session(self) -> SparkSession:
        """Create and configure Spark session.
        
        Returns:
            Configured Spark session.
        """
        builder = SparkSession.builder.appName(self.app_name)
        
        # Apply configuration
        spark_config = self.config.get('spark', {})
        
        # Default configurations for climate data processing
        default_config = {
            'spark.sql.adaptive.enabled': 'true',
            'spark.sql.adaptive.coalescePartitions.enabled': 'true',
            'spark.sql.adaptive.skewJoin.enabled': 'true',
            'spark.serializer': 'org.apache.spark.serializer.KryoSerializer',
            'spark.sql.execution.arrow.pyspark.enabled': 'true',
            'spark.sql.execution.arrow.maxRecordsPerBatch': '10000'
        }
        
        # Merge with user config
        final_config = {**default_config, **spark_config}
        
        for key, value in final_config.items():
            builder = builder.config(key, value)
        
        # Set master if specified
        master = self.config.get('master', 'local[*]')
        builder = builder.master(master)
        
        spark = builder.getOrCreate()
        
        # Set log level
        spark.sparkContext.setLogLevel(self.config.get('log_level', 'WARN'))
        
        self.logger.info(f"Spark session created: {spark.version}")
        return spark
    
    def load_climate_data(self, file_path: str, 
                         file_format: str = 'parquet',
                         schema: Optional[StructType] = None) -> SparkDataFrame:
        """Load climate data into Spark DataFrame.
        
        Args:
            file_path: Path to data file or directory.
            file_format: File format ('parquet', 'csv', 'json', 'netcdf').
            schema: Optional schema for the data.
            
        Returns:
            Spark DataFrame with climate data.
        """
        with log_operation(f"Loading {file_format} data from {file_path}", self.logger.name):
            if file_format.lower() == 'parquet':
                df = self.spark.read.parquet(file_path)
            elif file_format.lower() == 'csv':
                df = self.spark.read.option("header", "true").csv(file_path, schema=schema)
            elif file_format.lower() == 'json':
                df = self.spark.read.json(file_path, schema=schema)
            elif file_format.lower() == 'netcdf':
                # For NetCDF, we need to convert to a Spark-compatible format first
                df = self._load_netcdf_data(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            
            self.logger.info(f"Loaded {df.count()} records with {len(df.columns)} columns")
            return df
    
    def _load_netcdf_data(self, file_path: str) -> SparkDataFrame:
        """Load NetCDF data and convert to Spark DataFrame.
        
        Args:
            file_path: Path to NetCDF file.
            
        Returns:
            Spark DataFrame.
        """
        try:
            import xarray as xr
        except ImportError:
            raise ImportError("xarray is required for NetCDF support")
        
        # Load NetCDF data
        ds = xr.open_dataset(file_path)
        
        # Convert to pandas DataFrame
        df_pandas = ds.to_dataframe().reset_index()
        
        # Convert to Spark DataFrame
        df_spark = self.spark.createDataFrame(df_pandas)
        
        return df_spark
    
    def preprocess_climate_data(self, df: SparkDataFrame,
                              timestamp_col: str = 'timestamp',
                              value_cols: List[str] = None,
                              location_cols: List[str] = None) -> SparkDataFrame:
        """Preprocess climate data for anomaly detection.
        
        Args:
            df: Input Spark DataFrame.
            timestamp_col: Name of timestamp column.
            value_cols: List of value columns to process.
            location_cols: List of location columns (lat, lon).
            
        Returns:
            Preprocessed Spark DataFrame.
        """
        with log_operation("Preprocessing climate data", self.logger.name):
            processed_df = df
            
            # Handle missing values
            processed_df = self._handle_missing_values(processed_df, value_cols)
            
            # Add temporal features
            if timestamp_col in processed_df.columns:
                processed_df = self._add_temporal_features(processed_df, timestamp_col)
            
            # Add spatial features
            if location_cols and len(location_cols) >= 2:
                processed_df = self._add_spatial_features(processed_df, location_cols)
            
            # Normalize values
            if value_cols:
                processed_df = self._normalize_values(processed_df, value_cols)
            
            self.logger.info("Data preprocessing completed")
            return processed_df
    
    def _handle_missing_values(self, df: SparkDataFrame, 
                              value_cols: List[str]) -> SparkDataFrame:
        """Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame.
            value_cols: List of value columns.
            
        Returns:
            DataFrame with handled missing values.
        """
        if not value_cols:
            return df
        
        # Calculate statistics for imputation
        stats = df.select([mean(col(c)).alias(f"{c}_mean") for c in value_cols]).collect()[0]
        
        # Fill missing values with mean
        for col_name in value_cols:
            mean_val = stats[f"{col_name}_mean"]
            if mean_val is not None:
                df = df.fillna({col_name: mean_val})
        
        return df
    
    def _add_temporal_features(self, df: SparkDataFrame, 
                              timestamp_col: str) -> SparkDataFrame:
        """Add temporal features to the dataset.
        
        Args:
            df: Input DataFrame.
            timestamp_col: Timestamp column name.
            
        Returns:
            DataFrame with temporal features.
        """
        from pyspark.sql.functions import (
            year, month, dayofmonth, hour, dayofweek, 
            date_format, unix_timestamp
        )
        
        # Ensure timestamp column is properly typed
        df = df.withColumn(timestamp_col, col(timestamp_col).cast(TimestampType()))
        
        # Add temporal features
        df = df.withColumn("year", year(col(timestamp_col))) \
               .withColumn("month", month(col(timestamp_col))) \
               .withColumn("day", dayofmonth(col(timestamp_col))) \
               .withColumn("hour", hour(col(timestamp_col))) \
               .withColumn("day_of_week", dayofweek(col(timestamp_col))) \
               .withColumn("season", 
                          when(col("month").isin([12, 1, 2]), "winter")
                          .when(col("month").isin([3, 4, 5]), "spring")
                          .when(col("month").isin([6, 7, 8]), "summer")
                          .otherwise("autumn"))
        
        return df
    
    def _add_spatial_features(self, df: SparkDataFrame, 
                             location_cols: List[str]) -> SparkDataFrame:
        """Add spatial features to the dataset.
        
        Args:
            df: Input DataFrame.
            location_cols: List of location columns [lat, lon].
            
        Returns:
            DataFrame with spatial features.
        """
        lat_col, lon_col = location_cols[0], location_cols[1]
        
        # Add spatial grid features
        df = df.withColumn("lat_grid", (col(lat_col) / 5.0).cast(IntegerType()) * 5) \
               .withColumn("lon_grid", (col(lon_col) / 5.0).cast(IntegerType()) * 5)
        
        # Add distance from equator
        df = df.withColumn("distance_from_equator", spark_abs(col(lat_col)))
        
        return df
    
    def _normalize_values(self, df: SparkDataFrame, 
                         value_cols: List[str]) -> SparkDataFrame:
        """Normalize value columns using StandardScaler.
        
        Args:
            df: Input DataFrame.
            value_cols: List of value columns to normalize.
            
        Returns:
            DataFrame with normalized values.
        """
        # Create feature vector
        assembler = VectorAssembler(inputCols=value_cols, outputCol="features")
        df_assembled = assembler.transform(df)
        
        # Apply standard scaling
        scaler = StandardScaler(inputCol="features", outputCol="scaled_features",
                               withStd=True, withMean=True)
        scaler_model = scaler.fit(df_assembled)
        df_scaled = scaler_model.transform(df_assembled)
        
        # Extract scaled values back to individual columns
        from pyspark.ml.functions import vector_to_array
        df_scaled = df_scaled.withColumn("scaled_array", vector_to_array("scaled_features"))
        
        for i, col_name in enumerate(value_cols):
            df_scaled = df_scaled.withColumn(f"{col_name}_normalized", 
                                           col("scaled_array")[i])
        
        # Drop intermediate columns
        df_scaled = df_scaled.drop("features", "scaled_features", "scaled_array")
        
        return df_scaled
    
    def detect_spatial_anomalies(self, df: SparkDataFrame,
                                value_cols: List[str],
                                location_cols: List[str],
                                method: str = 'isolation_forest',
                                **kwargs) -> SparkDataFrame:
        """Detect spatial anomalies in climate data.
        
        Args:
            df: Input DataFrame.
            value_cols: List of value columns.
            location_cols: List of location columns.
            method: Detection method ('isolation_forest', 'clustering', 'statistical').
            **kwargs: Additional parameters for the method.
            
        Returns:
            DataFrame with spatial anomaly scores.
        """
        with log_operation(f"Detecting spatial anomalies using {method}", self.logger.name):
            if method == 'clustering':
                return self._detect_spatial_anomalies_clustering(df, value_cols, **kwargs)
            elif method == 'statistical':
                return self._detect_spatial_anomalies_statistical(df, value_cols, location_cols, **kwargs)
            else:
                raise ValueError(f"Unsupported spatial anomaly detection method: {method}")
    
    def _detect_spatial_anomalies_clustering(self, df: SparkDataFrame,
                                           value_cols: List[str],
                                           k: int = 10,
                                           **kwargs) -> SparkDataFrame:
        """Detect spatial anomalies using clustering.
        
        Args:
            df: Input DataFrame.
            value_cols: List of value columns.
            k: Number of clusters.
            **kwargs: Additional parameters.
            
        Returns:
            DataFrame with anomaly scores.
        """
        # Prepare features
        assembler = VectorAssembler(inputCols=value_cols, outputCol="features")
        df_features = assembler.transform(df)
        
        # Apply K-means clustering
        kmeans = KMeans(k=k, seed=42, featuresCol="features", predictionCol="cluster")
        model = kmeans.fit(df_features)
        df_clustered = model.transform(df_features)
        
        # Calculate distance to cluster center as anomaly score
        centers = model.clusterCenters()
        
        def calculate_distance_udf(cluster_id, features):
            """Calculate distance to cluster center."""
            if cluster_id < len(centers) and features is not None:
                center = centers[cluster_id]
                return float(np.linalg.norm(np.array(features) - center))
            return 0.0
        
        distance_udf = udf(calculate_distance_udf, DoubleType())
        
        df_anomaly = df_clustered.withColumn(
            "spatial_anomaly_score",
            distance_udf(col("cluster"), col("features"))
        )
        
        # Normalize anomaly scores
        max_score = df_anomaly.agg(spark_max("spatial_anomaly_score")).collect()[0][0]
        if max_score > 0:
            df_anomaly = df_anomaly.withColumn(
                "spatial_anomaly_score",
                col("spatial_anomaly_score") / max_score
            )
        
        return df_anomaly.drop("features", "cluster")
    
    def _detect_spatial_anomalies_statistical(self, df: SparkDataFrame,
                                            value_cols: List[str],
                                            location_cols: List[str],
                                            threshold: float = 3.0) -> SparkDataFrame:
        """Detect spatial anomalies using statistical methods.
        
        Args:
            df: Input DataFrame.
            value_cols: List of value columns.
            location_cols: List of location columns.
            threshold: Z-score threshold for anomaly detection.
            
        Returns:
            DataFrame with anomaly scores.
        """
        # Calculate spatial statistics for each grid cell
        lat_col, lon_col = location_cols[0], location_cols[1]
        
        # Create spatial windows
        spatial_window = Window.partitionBy("lat_grid", "lon_grid")
        
        df_stats = df
        for col_name in value_cols:
            # Calculate local statistics
            df_stats = df_stats.withColumn(
                f"{col_name}_local_mean",
                mean(col(col_name)).over(spatial_window)
            ).withColumn(
                f"{col_name}_local_std",
                stddev(col(col_name)).over(spatial_window)
            )
            
            # Calculate z-score
            df_stats = df_stats.withColumn(
                f"{col_name}_z_score",
                when(col(f"{col_name}_local_std") > 0,
                     spark_abs(col(col_name) - col(f"{col_name}_local_mean")) / col(f"{col_name}_local_std"))
                .otherwise(0.0)
            )
        
        # Combine z-scores into anomaly score
        z_score_cols = [f"{col}_z_score" for col in value_cols]
        
        # Calculate maximum z-score as anomaly indicator
        df_anomaly = df_stats.withColumn(
            "spatial_anomaly_score",
            spark_max(*[col(c) for c in z_score_cols])
        )
        
        # Normalize to 0-1 range
        df_anomaly = df_anomaly.withColumn(
            "spatial_anomaly_score",
            when(col("spatial_anomaly_score") > threshold, 1.0)
            .otherwise(col("spatial_anomaly_score") / threshold)
        )
        
        # Clean up intermediate columns
        cols_to_drop = [f"{col}_{suffix}" for col in value_cols 
                       for suffix in ['local_mean', 'local_std', 'z_score']]
        df_anomaly = df_anomaly.drop(*cols_to_drop)
        
        return df_anomaly
    
    def detect_temporal_anomalies(self, df: SparkDataFrame,
                                 value_cols: List[str],
                                 timestamp_col: str = 'timestamp',
                                 method: str = 'statistical',
                                 window_size: int = 30,
                                 **kwargs) -> SparkDataFrame:
        """Detect temporal anomalies in climate data.
        
        Args:
            df: Input DataFrame.
            value_cols: List of value columns.
            timestamp_col: Timestamp column name.
            method: Detection method ('statistical', 'seasonal').
            window_size: Window size for temporal analysis.
            **kwargs: Additional parameters.
            
        Returns:
            DataFrame with temporal anomaly scores.
        """
        with log_operation(f"Detecting temporal anomalies using {method}", self.logger.name):
            if method == 'statistical':
                return self._detect_temporal_anomalies_statistical(
                    df, value_cols, timestamp_col, window_size, **kwargs
                )
            elif method == 'seasonal':
                return self._detect_temporal_anomalies_seasonal(
                    df, value_cols, timestamp_col, **kwargs
                )
            else:
                raise ValueError(f"Unsupported temporal anomaly detection method: {method}")
    
    def _detect_temporal_anomalies_statistical(self, df: SparkDataFrame,
                                             value_cols: List[str],
                                             timestamp_col: str,
                                             window_size: int,
                                             threshold: float = 3.0) -> SparkDataFrame:
        """Detect temporal anomalies using statistical methods.
        
        Args:
            df: Input DataFrame.
            value_cols: List of value columns.
            timestamp_col: Timestamp column name.
            window_size: Rolling window size.
            threshold: Z-score threshold.
            
        Returns:
            DataFrame with temporal anomaly scores.
        """
        # Create temporal window
        window_spec = Window.orderBy(timestamp_col).rowsBetween(-window_size, window_size)
        
        df_stats = df
        for col_name in value_cols:
            # Calculate rolling statistics
            df_stats = df_stats.withColumn(
                f"{col_name}_rolling_mean",
                mean(col(col_name)).over(window_spec)
            ).withColumn(
                f"{col_name}_rolling_std",
                stddev(col(col_name)).over(window_spec)
            )
            
            # Calculate z-score
            df_stats = df_stats.withColumn(
                f"{col_name}_temporal_z_score",
                when(col(f"{col_name}_rolling_std") > 0,
                     spark_abs(col(col_name) - col(f"{col_name}_rolling_mean")) / col(f"{col_name}_rolling_std"))
                .otherwise(0.0)
            )
        
        # Combine temporal z-scores
        z_score_cols = [f"{col}_temporal_z_score" for col in value_cols]
        
        df_anomaly = df_stats.withColumn(
            "temporal_anomaly_score",
            spark_max(*[col(c) for c in z_score_cols])
        )
        
        # Normalize scores
        df_anomaly = df_anomaly.withColumn(
            "temporal_anomaly_score",
            when(col("temporal_anomaly_score") > threshold, 1.0)
            .otherwise(col("temporal_anomaly_score") / threshold)
        )
        
        # Clean up intermediate columns
        cols_to_drop = [f"{col}_{suffix}" for col in value_cols 
                       for suffix in ['rolling_mean', 'rolling_std', 'temporal_z_score']]
        df_anomaly = df_anomaly.drop(*cols_to_drop)
        
        return df_anomaly
    
    def _detect_temporal_anomalies_seasonal(self, df: SparkDataFrame,
                                          value_cols: List[str],
                                          timestamp_col: str,
                                          **kwargs) -> SparkDataFrame:
        """Detect temporal anomalies considering seasonal patterns.
        
        Args:
            df: Input DataFrame.
            value_cols: List of value columns.
            timestamp_col: Timestamp column name.
            **kwargs: Additional parameters.
            
        Returns:
            DataFrame with seasonal anomaly scores.
        """
        # Create seasonal windows
        seasonal_window = Window.partitionBy("month", "day")
        
        df_seasonal = df
        for col_name in value_cols:
            # Calculate seasonal statistics
            df_seasonal = df_seasonal.withColumn(
                f"{col_name}_seasonal_mean",
                mean(col(col_name)).over(seasonal_window)
            ).withColumn(
                f"{col_name}_seasonal_std",
                stddev(col(col_name)).over(seasonal_window)
            )
            
            # Calculate seasonal anomaly score
            df_seasonal = df_seasonal.withColumn(
                f"{col_name}_seasonal_anomaly",
                when(col(f"{col_name}_seasonal_std") > 0,
                     spark_abs(col(col_name) - col(f"{col_name}_seasonal_mean")) / col(f"{col_name}_seasonal_std"))
                .otherwise(0.0)
            )
        
        # Combine seasonal anomaly scores
        anomaly_cols = [f"{col}_seasonal_anomaly" for col in value_cols]
        
        df_anomaly = df_seasonal.withColumn(
            "temporal_anomaly_score",
            spark_max(*[col(c) for c in anomaly_cols])
        )
        
        # Normalize scores
        max_score = df_anomaly.agg(spark_max("temporal_anomaly_score")).collect()[0][0]
        if max_score > 0:
            df_anomaly = df_anomaly.withColumn(
                "temporal_anomaly_score",
                col("temporal_anomaly_score") / max_score
            )
        
        # Clean up intermediate columns
        cols_to_drop = [f"{col}_{suffix}" for col in value_cols 
                       for suffix in ['seasonal_mean', 'seasonal_std', 'seasonal_anomaly']]
        df_anomaly = df_anomaly.drop(*cols_to_drop)
        
        return df_anomaly
    
    def combine_anomaly_scores(self, df: SparkDataFrame,
                              spatial_col: str = 'spatial_anomaly_score',
                              temporal_col: str = 'temporal_anomaly_score',
                              method: str = 'weighted_average',
                              spatial_weight: float = 0.5,
                              temporal_weight: float = 0.5) -> SparkDataFrame:
        """Combine spatial and temporal anomaly scores.
        
        Args:
            df: DataFrame with spatial and temporal scores.
            spatial_col: Spatial anomaly score column name.
            temporal_col: Temporal anomaly score column name.
            method: Combination method ('weighted_average', 'max', 'product').
            spatial_weight: Weight for spatial score.
            temporal_weight: Weight for temporal score.
            
        Returns:
            DataFrame with combined anomaly scores.
        """
        if method == 'weighted_average':
            df = df.withColumn(
                "combined_anomaly_score",
                (col(spatial_col) * spatial_weight + 
                 col(temporal_col) * temporal_weight) / (spatial_weight + temporal_weight)
            )
        elif method == 'max':
            df = df.withColumn(
                "combined_anomaly_score",
                when(col(spatial_col) > col(temporal_col), col(spatial_col))
                .otherwise(col(temporal_col))
            )
        elif method == 'product':
            df = df.withColumn(
                "combined_anomaly_score",
                col(spatial_col) * col(temporal_col)
            )
        else:
            raise ValueError(f"Unsupported combination method: {method}")
        
        return df
    
    def aggregate_anomalies(self, df: SparkDataFrame,
                          group_cols: List[str],
                          anomaly_col: str = 'combined_anomaly_score',
                          aggregation_method: str = 'mean') -> SparkDataFrame:
        """Aggregate anomaly scores by specified columns.
        
        Args:
            df: Input DataFrame.
            group_cols: Columns to group by.
            anomaly_col: Anomaly score column name.
            aggregation_method: Aggregation method ('mean', 'max', 'count').
            
        Returns:
            Aggregated DataFrame.
        """
        if aggregation_method == 'mean':
            agg_df = df.groupBy(*group_cols).agg(
                mean(anomaly_col).alias(f"avg_{anomaly_col}"),
                count("*").alias("record_count")
            )
        elif aggregation_method == 'max':
            agg_df = df.groupBy(*group_cols).agg(
                spark_max(anomaly_col).alias(f"max_{anomaly_col}"),
                count("*").alias("record_count")
            )
        elif aggregation_method == 'count':
            # Count anomalies above threshold
            threshold = 0.5
            agg_df = df.filter(col(anomaly_col) > threshold) \
                      .groupBy(*group_cols) \
                      .agg(count("*").alias("anomaly_count"))
        else:
            raise ValueError(f"Unsupported aggregation method: {aggregation_method}")
        
        return agg_df
    
    def save_results(self, df: SparkDataFrame, output_path: str,
                    format: str = 'parquet', mode: str = 'overwrite',
                    partition_cols: Optional[List[str]] = None) -> None:
        """Save results to storage.
        
        Args:
            df: DataFrame to save.
            output_path: Output path.
            format: Output format ('parquet', 'csv', 'json').
            mode: Write mode ('overwrite', 'append').
            partition_cols: Columns to partition by.
        """
        with log_operation(f"Saving results to {output_path}", self.logger.name):
            writer = df.write.mode(mode)
            
            if partition_cols:
                writer = writer.partitionBy(*partition_cols)
            
            if format.lower() == 'parquet':
                writer.parquet(output_path)
            elif format.lower() == 'csv':
                writer.option("header", "true").csv(output_path)
            elif format.lower() == 'json':
                writer.json(output_path)
            else:
                raise ValueError(f"Unsupported output format: {format}")
            
            self.logger.info(f"Results saved to {output_path}")
    
    def get_processing_statistics(self, df: SparkDataFrame) -> Dict[str, Any]:
        """Get processing statistics for the DataFrame.
        
        Args:
            df: Input DataFrame.
            
        Returns:
            Dictionary with statistics.
        """
        stats = {
            'record_count': df.count(),
            'column_count': len(df.columns),
            'partitions': df.rdd.getNumPartitions(),
            'columns': df.columns
        }
        
        # Get memory usage if available
        try:
            stats['cached_memory'] = df.storageLevel.useMemory
        except:
            pass
        
        return stats
    
    def cache_dataframe(self, df: SparkDataFrame, name: str) -> SparkDataFrame:
        """Cache DataFrame for reuse.
        
        Args:
            df: DataFrame to cache.
            name: Cache name.
            
        Returns:
            Cached DataFrame.
        """
        cached_df = df.cache()
        self._cached_dfs[name] = cached_df
        self.logger.info(f"DataFrame cached as '{name}'")
        return cached_df
    
    def get_cached_dataframe(self, name: str) -> Optional[SparkDataFrame]:
        """Get cached DataFrame by name.
        
        Args:
            name: Cache name.
            
        Returns:
            Cached DataFrame or None.
        """
        return self._cached_dfs.get(name)
    
    def clear_cache(self, name: Optional[str] = None) -> None:
        """Clear cached DataFrames.
        
        Args:
            name: Specific cache name to clear. If None, clears all.
        """
        if name:
            if name in self._cached_dfs:
                self._cached_dfs[name].unpersist()
                del self._cached_dfs[name]
                self.logger.info(f"Cache '{name}' cleared")
        else:
            for cached_name, cached_df in self._cached_dfs.items():
                cached_df.unpersist()
            self._cached_dfs.clear()
            self.logger.info("All caches cleared")
    
    def stop(self) -> None:
        """Stop Spark session and clean up resources."""
        self.clear_cache()
        self.spark.stop()
        self.logger.info("Spark session stopped")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


class DistributedAnomalyDetector:
    """High-level distributed anomaly detection pipeline."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize distributed anomaly detector.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or get_config().get('distributed', {})
        self.logger = get_logger("cad.distributed.detector")
        
        # Initialize Spark processor
        self.processor = SparkClimateProcessor(config=config)
    
    def detect_anomalies(self, input_path: str, output_path: str,
                        value_cols: List[str],
                        timestamp_col: str = 'timestamp',
                        location_cols: List[str] = ['lat', 'lon'],
                        spatial_method: str = 'statistical',
                        temporal_method: str = 'statistical',
                        combination_method: str = 'weighted_average',
                        **kwargs) -> Dict[str, Any]:
        """Run complete distributed anomaly detection pipeline.
        
        Args:
            input_path: Input data path.
            output_path: Output results path.
            value_cols: List of value columns to analyze.
            timestamp_col: Timestamp column name.
            location_cols: Location columns [lat, lon].
            spatial_method: Spatial anomaly detection method.
            temporal_method: Temporal anomaly detection method.
            combination_method: Score combination method.
            **kwargs: Additional parameters.
            
        Returns:
            Processing results and statistics.
        """
        with log_operation("Running distributed anomaly detection", self.logger.name):
            # Load data
            df = self.processor.load_climate_data(
                input_path, 
                file_format=kwargs.get('input_format', 'parquet')
            )
            
            # Preprocess data
            df = self.processor.preprocess_climate_data(
                df, timestamp_col, value_cols, location_cols
            )
            
            # Cache preprocessed data
            df = self.processor.cache_dataframe(df, "preprocessed_data")
            
            # Detect spatial anomalies
            df = self.processor.detect_spatial_anomalies(
                df, value_cols, location_cols, method=spatial_method, **kwargs
            )
            
            # Detect temporal anomalies
            df = self.processor.detect_temporal_anomalies(
                df, value_cols, timestamp_col, method=temporal_method, **kwargs
            )
            
            # Combine anomaly scores
            df = self.processor.combine_anomaly_scores(
                df, method=combination_method,
                spatial_weight=kwargs.get('spatial_weight', 0.5),
                temporal_weight=kwargs.get('temporal_weight', 0.5)
            )
            
            # Add anomaly labels based on threshold
            threshold = kwargs.get('anomaly_threshold', 0.7)
            df = df.withColumn(
                "is_anomaly",
                when(col("combined_anomaly_score") > threshold, 1).otherwise(0)
            )
            
            # Save results
            partition_cols = kwargs.get('partition_cols', ['year', 'month'])
            self.processor.save_results(
                df, output_path,
                format=kwargs.get('output_format', 'parquet'),
                partition_cols=partition_cols
            )
            
            # Get processing statistics
            stats = self.processor.get_processing_statistics(df)
            
            # Calculate anomaly statistics
            anomaly_stats = df.agg(
                count("*").alias("total_records"),
                spark_sum("is_anomaly").alias("anomaly_count"),
                mean("combined_anomaly_score").alias("avg_anomaly_score"),
                spark_max("combined_anomaly_score").alias("max_anomaly_score")
            ).collect()[0]
            
            results = {
                'processing_stats': stats,
                'anomaly_stats': {
                    'total_records': anomaly_stats['total_records'],
                    'anomaly_count': anomaly_stats['anomaly_count'],
                    'anomaly_rate': anomaly_stats['anomaly_count'] / anomaly_stats['total_records'],
                    'avg_anomaly_score': anomaly_stats['avg_anomaly_score'],
                    'max_anomaly_score': anomaly_stats['max_anomaly_score']
                },
                'output_path': output_path,
                'timestamp': datetime.now().isoformat()
            }
            
            self.logger.info(f"Anomaly detection completed. Found {anomaly_stats['anomaly_count']} anomalies")
            return results
    
    def stop(self) -> None:
        """Stop the distributed processor."""
        self.processor.stop()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


# Convenience functions
def create_spark_processor(config: Optional[Dict[str, Any]] = None) -> SparkClimateProcessor:
    """Create a Spark climate processor.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Configured Spark processor.
    """
    return SparkClimateProcessor(config=config)


def run_distributed_anomaly_detection(input_path: str, output_path: str,
                                     value_cols: List[str],
                                     **kwargs) -> Dict[str, Any]:
    """Run distributed anomaly detection pipeline.
    
    Args:
        input_path: Input data path.
        output_path: Output results path.
        value_cols: List of value columns.
        **kwargs: Additional parameters.
        
    Returns:
        Processing results.
    """
    with DistributedAnomalyDetector() as detector:
        return detector.detect_anomalies(input_path, output_path, value_cols, **kwargs)