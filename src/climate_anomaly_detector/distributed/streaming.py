"""Real-time streaming processing module for ClimateAnomalyDetector.

This module provides real-time data processing capabilities for continuous
climate anomaly detection using Apache Kafka and streaming frameworks.
"""

import json
import time
import threading
from typing import Dict, List, Optional, Any, Callable, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from queue import Queue, Empty
import warnings

try:
    from kafka import KafkaProducer, KafkaConsumer
    from kafka.errors import KafkaError
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False
    KafkaProducer = None
    KafkaConsumer = None

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..utils.logger import get_logger, log_operation
from ..utils.config import get_config
from ..models.anomaly_detection import HybridAnomalyDetector
from ..alerts.alert_system import AlertSystem


@dataclass
class ClimateDataPoint:
    """Climate data point for streaming processing."""
    timestamp: datetime
    latitude: float
    longitude: float
    temperature: Optional[float] = None
    pressure: Optional[float] = None
    humidity: Optional[float] = None
    wind_speed: Optional[float] = None
    precipitation: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ClimateDataPoint':
        """Create from dictionary."""
        if isinstance(data['timestamp'], str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)
    
    def get_values(self) -> List[float]:
        """Get numeric values as list."""
        values = []
        for field in ['temperature', 'pressure', 'humidity', 'wind_speed', 'precipitation']:
            value = getattr(self, field)
            if value is not None:
                values.append(value)
        return values


@dataclass
class AnomalyResult:
    """Anomaly detection result."""
    data_point: ClimateDataPoint
    spatial_score: float
    temporal_score: float
    combined_score: float
    is_anomaly: bool
    confidence: float
    processing_time: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'data_point': self.data_point.to_dict(),
            'spatial_score': self.spatial_score,
            'temporal_score': self.temporal_score,
            'combined_score': self.combined_score,
            'is_anomaly': self.is_anomaly,
            'confidence': self.confidence,
            'processing_time': self.processing_time
        }


class StreamingDataSource:
    """Abstract base class for streaming data sources."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger(f"cad.streaming.{self.__class__.__name__.lower()}")
        self._running = False
        self._thread = None
    
    def start(self) -> None:
        """Start the data source."""
        if self._running:
            return
        
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.logger.info("Data source started")
    
    def stop(self) -> None:
        """Stop the data source."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        self.logger.info("Data source stopped")
    
    def _run(self) -> None:
        """Main execution loop - to be implemented by subclasses."""
        raise NotImplementedError
    
    def get_data(self) -> Optional[ClimateDataPoint]:
        """Get next data point - to be implemented by subclasses."""
        raise NotImplementedError


class KafkaDataSource(StreamingDataSource):
    """Kafka-based streaming data source."""
    
    def __init__(self, config: Dict[str, Any]):
        if not KAFKA_AVAILABLE:
            raise ImportError("Kafka is not available. Install with: pip install kafka-python")
        
        super().__init__(config)
        self.topic = config.get('topic', 'climate-data')
        self.bootstrap_servers = config.get('bootstrap_servers', ['localhost:9092'])
        self.group_id = config.get('group_id', 'climate-anomaly-detector')
        
        self.consumer = None
        self._data_queue = Queue(maxsize=config.get('queue_size', 1000))
    
    def _run(self) -> None:
        """Run Kafka consumer."""
        try:
            self.consumer = KafkaConsumer(
                self.topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                value_deserializer=lambda x: json.loads(x.decode('utf-8')),
                auto_offset_reset='latest',
                enable_auto_commit=True
            )
            
            self.logger.info(f"Connected to Kafka topic: {self.topic}")
            
            for message in self.consumer:
                if not self._running:
                    break
                
                try:
                    data_point = ClimateDataPoint.from_dict(message.value)
                    if not self._data_queue.full():
                        self._data_queue.put(data_point, timeout=1.0)
                    else:
                        self.logger.warning("Data queue is full, dropping message")
                except Exception as e:
                    self.logger.error(f"Error processing message: {e}")
                    
        except Exception as e:
            self.logger.error(f"Kafka consumer error: {e}")
        finally:
            if self.consumer:
                self.consumer.close()
    
    def get_data(self) -> Optional[ClimateDataPoint]:
        """Get next data point from queue."""
        try:
            return self._data_queue.get(timeout=0.1)
        except Empty:
            return None


class SimulatedDataSource(StreamingDataSource):
    """Simulated data source for testing."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.interval = config.get('interval', 1.0)  # seconds
        self.locations = config.get('locations', [
            {'lat': 40.7128, 'lon': -74.0060},  # New York
            {'lat': 51.5074, 'lon': -0.1278},   # London
            {'lat': 35.6762, 'lon': 139.6503},  # Tokyo
        ])
        self._data_queue = Queue(maxsize=config.get('queue_size', 100))
    
    def _run(self) -> None:
        """Generate simulated climate data."""
        while self._running:
            try:
                for location in self.locations:
                    if not self._running:
                        break
                    
                    # Generate realistic climate data with some anomalies
                    now = datetime.now()
                    
                    # Base values with seasonal variation
                    day_of_year = now.timetuple().tm_yday
                    seasonal_factor = np.sin(2 * np.pi * day_of_year / 365.25)
                    
                    # Temperature (Celsius)
                    base_temp = 15 + 10 * seasonal_factor + np.random.normal(0, 2)
                    
                    # Inject anomalies occasionally (5% chance)
                    if np.random.random() < 0.05:
                        base_temp += np.random.choice([-15, 15])  # Extreme temperature
                    
                    data_point = ClimateDataPoint(
                        timestamp=now,
                        latitude=location['lat'],
                        longitude=location['lon'],
                        temperature=base_temp,
                        pressure=1013.25 + np.random.normal(0, 10),
                        humidity=50 + 30 * np.random.random(),
                        wind_speed=5 + 10 * np.random.random(),
                        precipitation=max(0, np.random.exponential(2))
                    )
                    
                    if not self._data_queue.full():
                        self._data_queue.put(data_point)
                
                time.sleep(self.interval)
                
            except Exception as e:
                self.logger.error(f"Error generating data: {e}")
                time.sleep(1.0)
    
    def get_data(self) -> Optional[ClimateDataPoint]:
        """Get next simulated data point."""
        try:
            return self._data_queue.get(timeout=0.1)
        except Empty:
            return None


class StreamingAnomalyDetector:
    """Real-time streaming anomaly detector."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize streaming anomaly detector.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or get_config().get('streaming', {})
        self.logger = get_logger("cad.streaming.detector")
        
        # Initialize components
        self.anomaly_detector = HybridAnomalyDetector()
        self.alert_system = AlertSystem()
        
        # Data sources
        self.data_sources: List[StreamingDataSource] = []
        
        # Processing configuration
        self.batch_size = self.config.get('batch_size', 10)
        self.processing_interval = self.config.get('processing_interval', 5.0)
        self.anomaly_threshold = self.config.get('anomaly_threshold', 0.7)
        
        # State management
        self._running = False
        self._processing_thread = None
        self._data_buffer = []
        self._historical_data = []
        self.max_history = self.config.get('max_history', 1000)
        
        # Statistics
        self.stats = {
            'processed_count': 0,
            'anomaly_count': 0,
            'processing_times': [],
            'start_time': None
        }
        
        # Redis cache for state persistence
        self.redis_client = None
        if REDIS_AVAILABLE and self.config.get('redis', {}).get('enabled', False):
            self._init_redis()
    
    def _init_redis(self) -> None:
        """Initialize Redis connection."""
        try:
            redis_config = self.config.get('redis', {})
            self.redis_client = redis.Redis(
                host=redis_config.get('host', 'localhost'),
                port=redis_config.get('port', 6379),
                db=redis_config.get('db', 0),
                decode_responses=True
            )
            self.redis_client.ping()
            self.logger.info("Redis connection established")
        except Exception as e:
            self.logger.warning(f"Redis connection failed: {e}")
            self.redis_client = None
    
    def add_data_source(self, source_type: str, config: Dict[str, Any]) -> None:
        """Add a data source.
        
        Args:
            source_type: Type of data source ('kafka', 'simulated').
            config: Source configuration.
        """
        if source_type.lower() == 'kafka':
            source = KafkaDataSource(config)
        elif source_type.lower() == 'simulated':
            source = SimulatedDataSource(config)
        else:
            raise ValueError(f"Unsupported data source type: {source_type}")
        
        self.data_sources.append(source)
        self.logger.info(f"Added {source_type} data source")
    
    def start(self) -> None:
        """Start the streaming anomaly detector."""
        if self._running:
            return
        
        self.logger.info("Starting streaming anomaly detector")
        self._running = True
        self.stats['start_time'] = datetime.now()
        
        # Start data sources
        for source in self.data_sources:
            source.start()
        
        # Start processing thread
        self._processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._processing_thread.start()
        
        self.logger.info("Streaming anomaly detector started")
    
    def stop(self) -> None:
        """Stop the streaming anomaly detector."""
        if not self._running:
            return
        
        self.logger.info("Stopping streaming anomaly detector")
        self._running = False
        
        # Stop data sources
        for source in self.data_sources:
            source.stop()
        
        # Wait for processing thread
        if self._processing_thread:
            self._processing_thread.join(timeout=10.0)
        
        self.logger.info("Streaming anomaly detector stopped")
    
    def _processing_loop(self) -> None:
        """Main processing loop."""
        while self._running:
            try:
                # Collect data from all sources
                new_data = []
                for source in self.data_sources:
                    data_point = source.get_data()
                    if data_point:
                        new_data.append(data_point)
                
                # Add to buffer
                self._data_buffer.extend(new_data)
                
                # Process batch if ready
                if len(self._data_buffer) >= self.batch_size:
                    batch = self._data_buffer[:self.batch_size]
                    self._data_buffer = self._data_buffer[self.batch_size:]
                    
                    self._process_batch(batch)
                
                time.sleep(0.1)  # Small delay to prevent busy waiting
                
            except Exception as e:
                self.logger.error(f"Error in processing loop: {e}")
                time.sleep(1.0)
    
    def _process_batch(self, batch: List[ClimateDataPoint]) -> None:
        """Process a batch of data points.
        
        Args:
            batch: List of data points to process.
        """
        start_time = time.time()
        
        try:
            # Convert to DataFrame for processing
            data_list = []
            for point in batch:
                row = {
                    'timestamp': point.timestamp,
                    'latitude': point.latitude,
                    'longitude': point.longitude,
                    **{k: v for k, v in point.__dict__.items() 
                       if k not in ['timestamp', 'latitude', 'longitude', 'metadata'] and v is not None}
                }
                data_list.append(row)
            
            if not data_list:
                return
            
            df = pd.DataFrame(data_list)
            
            # Prepare historical data for temporal analysis
            if self._historical_data:
                historical_df = pd.DataFrame([
                    {
                        'timestamp': point.timestamp,
                        'latitude': point.latitude,
                        'longitude': point.longitude,
                        **{k: v for k, v in point.__dict__.items() 
                           if k not in ['timestamp', 'latitude', 'longitude', 'metadata'] and v is not None}
                    }
                    for point in self._historical_data[-100:]  # Use last 100 points
                ])
                
                # Combine with current batch
                combined_df = pd.concat([historical_df, df], ignore_index=True)
            else:
                combined_df = df
            
            # Detect anomalies
            value_cols = [col for col in df.columns 
                         if col not in ['timestamp', 'latitude', 'longitude']]
            
            if value_cols:
                results = self.anomaly_detector.detect_anomalies(
                    combined_df,
                    value_columns=value_cols,
                    timestamp_column='timestamp',
                    location_columns=['latitude', 'longitude']
                )
                
                # Process results for current batch
                batch_results = results.tail(len(batch))
                
                # Create anomaly results
                anomaly_results = []
                for i, (_, row) in enumerate(batch_results.iterrows()):
                    result = AnomalyResult(
                        data_point=batch[i],
                        spatial_score=row.get('spatial_anomaly_score', 0.0),
                        temporal_score=row.get('temporal_anomaly_score', 0.0),
                        combined_score=row.get('combined_anomaly_score', 0.0),
                        is_anomaly=row.get('combined_anomaly_score', 0.0) > self.anomaly_threshold,
                        confidence=min(1.0, row.get('combined_anomaly_score', 0.0)),
                        processing_time=time.time() - start_time
                    )
                    anomaly_results.append(result)
                
                # Handle anomalies
                self._handle_anomaly_results(anomaly_results)
                
                # Update statistics
                self.stats['processed_count'] += len(batch)
                self.stats['anomaly_count'] += sum(1 for r in anomaly_results if r.is_anomaly)
                self.stats['processing_times'].append(time.time() - start_time)
                
                # Keep only recent processing times
                if len(self.stats['processing_times']) > 100:
                    self.stats['processing_times'] = self.stats['processing_times'][-100:]
            
            # Update historical data
            self._historical_data.extend(batch)
            if len(self._historical_data) > self.max_history:
                self._historical_data = self._historical_data[-self.max_history:]
            
            # Cache state if Redis is available
            if self.redis_client:
                self._cache_state()
                
        except Exception as e:
            self.logger.error(f"Error processing batch: {e}")
    
    def _handle_anomaly_results(self, results: List[AnomalyResult]) -> None:
        """Handle anomaly detection results.
        
        Args:
            results: List of anomaly results.
        """
        for result in results:
            if result.is_anomaly:
                self.logger.warning(
                    f"Anomaly detected: {result.data_point.latitude:.2f}, "
                    f"{result.data_point.longitude:.2f} at {result.data_point.timestamp} "
                    f"(score: {result.combined_score:.3f})"
                )
                
                # Send alert
                try:
                    alert_data = {
                        'type': 'climate_anomaly',
                        'severity': 'high' if result.combined_score > 0.9 else 'medium',
                        'location': {
                            'latitude': result.data_point.latitude,
                            'longitude': result.data_point.longitude
                        },
                        'timestamp': result.data_point.timestamp.isoformat(),
                        'anomaly_score': result.combined_score,
                        'confidence': result.confidence,
                        'data': result.data_point.to_dict()
                    }
                    
                    # This would typically send to alert system
                    # self.alert_system.send_alert(alert_data)
                    
                except Exception as e:
                    self.logger.error(f"Error sending alert: {e}")
    
    def _cache_state(self) -> None:
        """Cache current state to Redis."""
        try:
            state = {
                'stats': self.stats,
                'last_update': datetime.now().isoformat(),
                'historical_data_count': len(self._historical_data)
            }
            
            self.redis_client.setex(
                'streaming_detector_state',
                3600,  # 1 hour TTL
                json.dumps(state, default=str)
            )
        except Exception as e:
            self.logger.error(f"Error caching state: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics.
        
        Returns:
            Dictionary with statistics.
        """
        if self.stats['start_time']:
            runtime = (datetime.now() - self.stats['start_time']).total_seconds()
        else:
            runtime = 0
        
        avg_processing_time = (
            np.mean(self.stats['processing_times']) 
            if self.stats['processing_times'] else 0
        )
        
        return {
            'runtime_seconds': runtime,
            'processed_count': self.stats['processed_count'],
            'anomaly_count': self.stats['anomaly_count'],
            'anomaly_rate': (
                self.stats['anomaly_count'] / self.stats['processed_count'] 
                if self.stats['processed_count'] > 0 else 0
            ),
            'processing_rate': (
                self.stats['processed_count'] / runtime 
                if runtime > 0 else 0
            ),
            'avg_processing_time': avg_processing_time,
            'buffer_size': len(self._data_buffer),
            'historical_data_size': len(self._historical_data),
            'active_sources': len([s for s in self.data_sources if s._running])
        }
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


class KafkaDataProducer:
    """Kafka producer for sending climate data."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize Kafka producer.
        
        Args:
            config: Producer configuration.
        """
        if not KAFKA_AVAILABLE:
            raise ImportError("Kafka is not available. Install with: pip install kafka-python")
        
        self.config = config
        self.logger = get_logger("cad.streaming.producer")
        
        self.topic = config.get('topic', 'climate-data')
        self.bootstrap_servers = config.get('bootstrap_servers', ['localhost:9092'])
        
        self.producer = KafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda x: json.dumps(x).encode('utf-8'),
            key_serializer=lambda x: x.encode('utf-8') if x else None
        )
    
    def send_data(self, data_point: ClimateDataPoint, key: Optional[str] = None) -> None:
        """Send climate data point to Kafka.
        
        Args:
            data_point: Climate data point to send.
            key: Optional message key.
        """
        try:
            message = data_point.to_dict()
            future = self.producer.send(self.topic, value=message, key=key)
            
            # Optional: wait for confirmation
            # record_metadata = future.get(timeout=10)
            
        except Exception as e:
            self.logger.error(f"Error sending data to Kafka: {e}")
    
    def close(self) -> None:
        """Close the producer."""
        self.producer.close()


# Convenience functions
def create_streaming_detector(config: Optional[Dict[str, Any]] = None) -> StreamingAnomalyDetector:
    """Create a streaming anomaly detector.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Configured streaming detector.
    """
    return StreamingAnomalyDetector(config)


def run_streaming_detection(sources_config: List[Dict[str, Any]],
                          detector_config: Optional[Dict[str, Any]] = None,
                          duration: Optional[float] = None) -> Dict[str, Any]:
    """Run streaming anomaly detection.
    
    Args:
        sources_config: List of data source configurations.
        detector_config: Detector configuration.
        duration: Optional duration to run (seconds).
        
    Returns:
        Final statistics.
    """
    with StreamingAnomalyDetector(detector_config) as detector:
        # Add data sources
        for source_config in sources_config:
            source_type = source_config.pop('type')
            detector.add_data_source(source_type, source_config)
        
        # Run for specified duration or indefinitely
        if duration:
            time.sleep(duration)
        else:
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
        
        return detector.get_statistics()