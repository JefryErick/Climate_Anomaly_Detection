"""Logging utilities for ClimateAnomalyDetector.

This module provides centralized logging configuration and utilities
for the CAD framework.
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

from .config import get_config


class Logger:
    """Enhanced logger for CAD framework.
    
    Provides structured logging with multiple handlers, log rotation,
    and performance monitoring capabilities.
    """
    
    _loggers: Dict[str, logging.Logger] = {}
    _initialized = False
    
    @classmethod
    def get_logger(cls, name: str = "cad") -> logging.Logger:
        """Get or create a logger instance.
        
        Args:
            name: Logger name.
            
        Returns:
            Configured logger instance.
        """
        if not cls._initialized:
            cls._setup_logging()
        
        if name not in cls._loggers:
            cls._loggers[name] = cls._create_logger(name)
        
        return cls._loggers[name]
    
    @classmethod
    def _setup_logging(cls) -> None:
        """Setup global logging configuration."""
        config = get_config()
        
        # Create logs directory if it doesn't exist
        log_file = config.get('logging.file', 'logs/cad.log')
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        
        cls._initialized = True
    
    @classmethod
    def _create_logger(cls, name: str) -> logging.Logger:
        """Create and configure a logger.
        
        Args:
            name: Logger name.
            
        Returns:
            Configured logger.
        """
        config = get_config()
        
        # Create logger
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, config.get('logging.level', 'INFO')))
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # Create formatters
        detailed_formatter = logging.Formatter(
            config.get('logging.format', 
                      '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )
        
        simple_formatter = logging.Formatter(
            '%(levelname)s - %(message)s'
        )
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(simple_formatter)
        logger.addHandler(console_handler)
        
        # File handler with rotation
        log_file = config.get('logging.file', 'logs/cad.log')
        max_bytes = cls._parse_size(config.get('logging.max_file_size', '10MB'))
        backup_count = config.get('logging.backup_count', 5)
        
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)
        
        # Error file handler
        error_log_file = log_file.replace('.log', '_error.log')
        error_handler = logging.handlers.RotatingFileHandler(
            error_log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(detailed_formatter)
        logger.addHandler(error_handler)
        
        return logger
    
    @staticmethod
    def _parse_size(size_str: str) -> int:
        """Parse size string to bytes.
        
        Args:
            size_str: Size string (e.g., '10MB', '1GB').
            
        Returns:
            Size in bytes.
        """
        size_str = size_str.upper().strip()
        
        if size_str.endswith('KB'):
            return int(size_str[:-2]) * 1024
        elif size_str.endswith('MB'):
            return int(size_str[:-2]) * 1024 * 1024
        elif size_str.endswith('GB'):
            return int(size_str[:-2]) * 1024 * 1024 * 1024
        else:
            return int(size_str)


class PerformanceLogger:
    """Performance monitoring and logging utilities."""
    
    def __init__(self, logger_name: str = "cad.performance"):
        """Initialize performance logger.
        
        Args:
            logger_name: Name for the performance logger.
        """
        self.logger = Logger.get_logger(logger_name)
        self._start_times: Dict[str, float] = {}
    
    def start_timer(self, operation: str) -> None:
        """Start timing an operation.
        
        Args:
            operation: Name of the operation being timed.
        """
        import time
        self._start_times[operation] = time.time()
        self.logger.debug(f"Started timing: {operation}")
    
    def end_timer(self, operation: str, log_level: str = "INFO") -> float:
        """End timing an operation and log the duration.
        
        Args:
            operation: Name of the operation being timed.
            log_level: Log level for the duration message.
            
        Returns:
            Duration in seconds.
            
        Raises:
            KeyError: If operation timer was not started.
        """
        import time
        
        if operation not in self._start_times:
            raise KeyError(f"Timer for operation '{operation}' was not started")
        
        duration = time.time() - self._start_times[operation]
        del self._start_times[operation]
        
        log_method = getattr(self.logger, log_level.lower())
        log_method(f"Operation '{operation}' completed in {duration:.4f} seconds")
        
        return duration
    
    def log_memory_usage(self, operation: str = "current") -> None:
        """Log current memory usage.
        
        Args:
            operation: Description of the current operation.
        """
        try:
            import psutil
            process = psutil.Process()
            memory_info = process.memory_info()
            
            self.logger.info(
                f"Memory usage for {operation}: "
                f"RSS={memory_info.rss / 1024 / 1024:.2f}MB, "
                f"VMS={memory_info.vms / 1024 / 1024:.2f}MB"
            )
        except ImportError:
            self.logger.warning("psutil not available for memory monitoring")
    
    def log_system_info(self) -> None:
        """Log system information."""
        try:
            import psutil
            
            # CPU info
            cpu_count = psutil.cpu_count()
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Memory info
            memory = psutil.virtual_memory()
            
            # Disk info
            disk = psutil.disk_usage('/')
            
            self.logger.info(
                f"System Info - "
                f"CPU: {cpu_count} cores ({cpu_percent}% used), "
                f"Memory: {memory.total / 1024**3:.2f}GB total "
                f"({memory.percent}% used), "
                f"Disk: {disk.total / 1024**3:.2f}GB total "
                f"({disk.percent}% used)"
            )
        except ImportError:
            self.logger.warning("psutil not available for system monitoring")


class ContextLogger:
    """Context manager for automatic operation timing and logging."""
    
    def __init__(self, operation: str, logger_name: str = "cad", 
                 log_level: str = "INFO"):
        """Initialize context logger.
        
        Args:
            operation: Name of the operation being logged.
            logger_name: Name of the logger to use.
            log_level: Log level for messages.
        """
        self.operation = operation
        self.logger = Logger.get_logger(logger_name)
        self.perf_logger = PerformanceLogger(f"{logger_name}.performance")
        self.log_level = log_level
    
    def __enter__(self):
        """Enter context and start timing."""
        log_method = getattr(self.logger, self.log_level.lower())
        log_method(f"Starting operation: {self.operation}")
        self.perf_logger.start_timer(self.operation)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context and log completion or error."""
        log_method = getattr(self.logger, self.log_level.lower())
        
        if exc_type is None:
            duration = self.perf_logger.end_timer(self.operation, self.log_level)
            log_method(f"Completed operation: {self.operation} ({duration:.4f}s)")
        else:
            self.logger.error(
                f"Operation failed: {self.operation} - {exc_type.__name__}: {exc_val}"
            )
        
        return False  # Don't suppress exceptions


# Convenience functions
def get_logger(name: str = "cad") -> logging.Logger:
    """Get a logger instance.
    
    Args:
        name: Logger name.
        
    Returns:
        Configured logger instance.
    """
    return Logger.get_logger(name)


def log_operation(operation: str, logger_name: str = "cad", 
                  log_level: str = "INFO") -> ContextLogger:
    """Create a context manager for logging operations.
    
    Args:
        operation: Name of the operation.
        logger_name: Logger name.
        log_level: Log level.
        
    Returns:
        Context manager for operation logging.
    """
    return ContextLogger(operation, logger_name, log_level)


def setup_logging(config_path: Optional[str] = None) -> None:
    """Setup logging configuration.
    
    Args:
        config_path: Path to configuration file.
    """
    if config_path:
        from .config import Config, set_config
        set_config(Config(config_path))
    
    Logger._setup_logging()