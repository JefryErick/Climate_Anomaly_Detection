"""Alerts module for ClimateAnomalyDetector.

This module provides alert generation and notification capabilities.
"""

from .alert_system import (
    AlertChannel,
    EmailAlertChannel,
    WebhookAlertChannel,
    SlackAlertChannel,
    Alert,
    AlertVisualizer,
    AlertSystem
)

__all__ = [
    'AlertChannel',
    'EmailAlertChannel',
    'WebhookAlertChannel',
    'SlackAlertChannel',
    'Alert',
    'AlertVisualizer',
    'AlertSystem'
]