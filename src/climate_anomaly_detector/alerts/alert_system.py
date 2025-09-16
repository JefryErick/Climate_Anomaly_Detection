"""Alert system for ClimateAnomalyDetector.

This module provides comprehensive alerting capabilities including
notifications, visualizations, and reporting for detected anomalies.
"""

import pandas as pd
import numpy as np
import xarray as xr
from typing import Dict, List, Optional, Union, Any, Callable
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import requests
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import folium
from folium import plugins
import warnings

from ..utils.logger import get_logger, log_operation
from ..utils.config import get_config


class AlertChannel(ABC):
    """Abstract base class for alert channels."""
    
    def __init__(self, channel_id: str, config: Dict[str, Any]):
        """Initialize alert channel.
        
        Args:
            channel_id: Unique identifier for the channel.
            config: Configuration dictionary for the channel.
        """
        self.channel_id = channel_id
        self.config = config
        self.logger = get_logger(f"cad.alerts.{channel_id}")
    
    @abstractmethod
    def send_alert(self, alert: 'Alert') -> bool:
        """Send an alert through this channel.
        
        Args:
            alert: Alert object to send.
            
        Returns:
            True if alert was sent successfully, False otherwise.
        """
        pass


class EmailAlertChannel(AlertChannel):
    """Email alert channel."""
    
    def send_alert(self, alert: 'Alert') -> bool:
        """Send alert via email.
        
        Args:
            alert: Alert to send.
            
        Returns:
            True if email was sent successfully.
        """
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.config['smtp_user']
            msg['To'] = ', '.join(alert.recipients)
            msg['Subject'] = f"Climate Anomaly Alert: {alert.title}"
            
            # Create email body
            body = self._create_email_body(alert)
            msg.attach(MIMEText(body, 'html'))
            
            # Attach files if any
            for attachment in alert.attachments:
                self._attach_file(msg, attachment)
            
            # Send email
            server = smtplib.SMTP(self.config['smtp_server'], self.config['smtp_port'])
            server.starttls()
            server.login(self.config['smtp_user'], self.config['smtp_password'])
            server.send_message(msg)
            server.quit()
            
            self.logger.info(f"Email alert sent successfully: {alert.alert_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to send email alert: {e}")
            return False
    
    def _create_email_body(self, alert: 'Alert') -> str:
        """Create HTML email body.
        
        Args:
            alert: Alert object.
            
        Returns:
            HTML email body.
        """
        html_template = """
        <html>
        <head>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                .header { background-color: #f44336; color: white; padding: 10px; border-radius: 5px; }
                .content { margin: 20px 0; }
                .severity-high { color: #f44336; font-weight: bold; }
                .severity-medium { color: #ff9800; font-weight: bold; }
                .severity-low { color: #4caf50; font-weight: bold; }
                .details { background-color: #f5f5f5; padding: 15px; border-radius: 5px; }
                .footer { margin-top: 20px; font-size: 12px; color: #666; }
            </style>
        </head>
        <body>
            <div class="header">
                <h2>🌡️ Climate Anomaly Detection Alert</h2>
            </div>
            
            <div class="content">
                <h3>{title}</h3>
                <p><strong>Alert ID:</strong> {alert_id}</p>
                <p><strong>Timestamp:</strong> {timestamp}</p>
                <p><strong>Severity:</strong> <span class="severity-{severity_lower}">{severity}</span></p>
                <p><strong>Location:</strong> {location}</p>
                
                <div class="details">
                    <h4>Description</h4>
                    <p>{description}</p>
                    
                    <h4>Anomaly Details</h4>
                    <ul>
                        <li><strong>Variable:</strong> {variable}</li>
                        <li><strong>Anomaly Score:</strong> {anomaly_score:.4f}</li>
                        <li><strong>Detection Method:</strong> {detection_method}</li>
                        <li><strong>Confidence:</strong> {confidence:.2%}</li>
                    </ul>
                    
                    <h4>Recommendations</h4>
                    <p>{recommendations}</p>
                </div>
            </div>
            
            <div class="footer">
                <p>This alert was generated by the Climate Anomaly Detector (CAD) system.</p>
                <p>For more information, please contact the system administrator.</p>
            </div>
        </body>
        </html>
        """
        
        return html_template.format(
            title=alert.title,
            alert_id=alert.alert_id,
            timestamp=alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC'),
            severity=alert.severity.upper(),
            severity_lower=alert.severity.lower(),
            location=alert.metadata.get('location', 'Global'),
            description=alert.description,
            variable=alert.metadata.get('variable', 'Unknown'),
            anomaly_score=alert.metadata.get('anomaly_score', 0.0),
            detection_method=alert.metadata.get('detection_method', 'Unknown'),
            confidence=alert.metadata.get('confidence', 0.0),
            recommendations=alert.metadata.get('recommendations', 'Monitor the situation closely.')
        )
    
    def _attach_file(self, msg: MIMEMultipart, file_path: str) -> None:
        """Attach file to email message.
        
        Args:
            msg: Email message object.
            file_path: Path to file to attach.
        """
        try:
            with open(file_path, 'rb') as attachment:
                part = MIMEBase('application', 'octet-stream')
                part.set_payload(attachment.read())
            
            encoders.encode_base64(part)
            part.add_header(
                'Content-Disposition',
                f'attachment; filename= {Path(file_path).name}'
            )
            msg.attach(part)
            
        except Exception as e:
            self.logger.warning(f"Failed to attach file {file_path}: {e}")


class WebhookAlertChannel(AlertChannel):
    """Webhook alert channel for integration with external systems."""
    
    def send_alert(self, alert: 'Alert') -> bool:
        """Send alert via webhook.
        
        Args:
            alert: Alert to send.
            
        Returns:
            True if webhook was called successfully.
        """
        try:
            # Prepare payload
            payload = {
                'alert_id': alert.alert_id,
                'title': alert.title,
                'description': alert.description,
                'severity': alert.severity,
                'timestamp': alert.timestamp.isoformat(),
                'recipients': alert.recipients,
                'metadata': alert.metadata
            }
            
            # Send webhook request
            response = requests.post(
                self.config['webhook_url'],
                json=payload,
                headers=self.config.get('headers', {}),
                timeout=self.config.get('timeout', 30)
            )
            response.raise_for_status()
            
            self.logger.info(f"Webhook alert sent successfully: {alert.alert_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to send webhook alert: {e}")
            return False


class SlackAlertChannel(AlertChannel):
    """Slack alert channel."""
    
    def send_alert(self, alert: 'Alert') -> bool:
        """Send alert to Slack.
        
        Args:
            alert: Alert to send.
            
        Returns:
            True if Slack message was sent successfully.
        """
        try:
            # Create Slack message
            slack_message = {
                'text': f"Climate Anomaly Alert: {alert.title}",
                'attachments': [
                    {
                        'color': self._get_severity_color(alert.severity),
                        'fields': [
                            {
                                'title': 'Alert ID',
                                'value': alert.alert_id,
                                'short': True
                            },
                            {
                                'title': 'Severity',
                                'value': alert.severity.upper(),
                                'short': True
                            },
                            {
                                'title': 'Timestamp',
                                'value': alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC'),
                                'short': True
                            },
                            {
                                'title': 'Location',
                                'value': alert.metadata.get('location', 'Global'),
                                'short': True
                            },
                            {
                                'title': 'Description',
                                'value': alert.description,
                                'short': False
                            }
                        ]
                    }
                ]
            }
            
            # Send to Slack
            response = requests.post(
                self.config['webhook_url'],
                json=slack_message,
                timeout=30
            )
            response.raise_for_status()
            
            self.logger.info(f"Slack alert sent successfully: {alert.alert_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to send Slack alert: {e}")
            return False
    
    def _get_severity_color(self, severity: str) -> str:
        """Get color code for severity level.
        
        Args:
            severity: Severity level.
            
        Returns:
            Hex color code.
        """
        colors = {
            'low': '#36a64f',
            'medium': '#ff9800',
            'high': '#f44336',
            'critical': '#9c27b0'
        }
        return colors.get(severity.lower(), '#36a64f')


class Alert:
    """Alert object containing all alert information."""
    
    def __init__(self, alert_id: str, title: str, description: str,
                 severity: str, recipients: List[str],
                 metadata: Optional[Dict[str, Any]] = None,
                 attachments: Optional[List[str]] = None):
        """Initialize alert.
        
        Args:
            alert_id: Unique alert identifier.
            title: Alert title.
            description: Alert description.
            severity: Severity level ('low', 'medium', 'high', 'critical').
            recipients: List of recipients.
            metadata: Additional metadata.
            attachments: List of file paths to attach.
        """
        self.alert_id = alert_id
        self.title = title
        self.description = description
        self.severity = severity
        self.recipients = recipients
        self.metadata = metadata or {}
        self.attachments = attachments or []
        self.timestamp = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert alert to dictionary.
        
        Returns:
            Alert as dictionary.
        """
        return {
            'alert_id': self.alert_id,
            'title': self.title,
            'description': self.description,
            'severity': self.severity,
            'recipients': self.recipients,
            'metadata': self.metadata,
            'attachments': self.attachments,
            'timestamp': self.timestamp.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Alert':
        """Create alert from dictionary.
        
        Args:
            data: Alert data dictionary.
            
        Returns:
            Alert object.
        """
        alert = cls(
            alert_id=data['alert_id'],
            title=data['title'],
            description=data['description'],
            severity=data['severity'],
            recipients=data['recipients'],
            metadata=data.get('metadata', {}),
            attachments=data.get('attachments', [])
        )
        
        if 'timestamp' in data:
            alert.timestamp = datetime.fromisoformat(data['timestamp'])
        
        return alert


class AlertVisualizer:
    """Visualization utilities for alerts and anomalies."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize alert visualizer.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        self.logger = get_logger("cad.alerts.visualizer")
    
    def create_anomaly_map(self, data: xr.Dataset, 
                          anomaly_var: str,
                          output_path: Optional[str] = None) -> str:
        """Create interactive map of spatial anomalies.
        
        Args:
            data: Dataset with anomaly information.
            anomaly_var: Name of anomaly variable.
            output_path: Output file path. If None, generates temporary file.
            
        Returns:
            Path to generated map file.
        """
        with log_operation("Creating anomaly map", self.logger.name):
            if output_path is None:
                output_path = f"anomaly_map_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            
            # Get anomaly data
            if anomaly_var not in data.data_vars:
                raise ValueError(f"Anomaly variable '{anomaly_var}' not found in dataset")
            
            anomaly_data = data[anomaly_var]
            
            # Create base map
            center_lat = float(anomaly_data.lat.mean())
            center_lon = float(anomaly_data.lon.mean())
            
            m = folium.Map(
                location=[center_lat, center_lon],
                zoom_start=4,
                tiles='OpenStreetMap'
            )
            
            # Add anomaly data as heatmap
            if 'time' in anomaly_data.dims:
                # Use latest time step
                latest_data = anomaly_data.isel(time=-1)
            else:
                latest_data = anomaly_data
            
            # Convert to points for heatmap
            heat_data = []
            for lat_idx, lat in enumerate(latest_data.lat.values):
                for lon_idx, lon in enumerate(latest_data.lon.values):
                    value = float(latest_data.isel(lat=lat_idx, lon=lon_idx).values)
                    if not np.isnan(value) and value > 0:  # Only anomalies
                        heat_data.append([lat, lon, value])
            
            # Add heatmap layer
            if heat_data:
                plugins.HeatMap(heat_data, radius=15, blur=10).add_to(m)
            
            # Add markers for high-severity anomalies
            threshold = np.percentile([point[2] for point in heat_data], 90) if heat_data else 0
            for lat, lon, value in heat_data:
                if value > threshold:
                    folium.CircleMarker(
                        location=[lat, lon],
                        radius=8,
                        popup=f"Anomaly Score: {value:.3f}",
                        color='red',
                        fill=True,
                        fillColor='red',
                        fillOpacity=0.7
                    ).add_to(m)
            
            # Save map
            m.save(output_path)
            self.logger.info(f"Anomaly map saved to {output_path}")
            
            return output_path
    
    def create_time_series_plot(self, data: Union[pd.DataFrame, xr.Dataset],
                               anomaly_vars: List[str],
                               output_path: Optional[str] = None) -> str:
        """Create time series plot with anomaly indicators.
        
        Args:
            data: Data with time series and anomaly information.
            anomaly_vars: List of anomaly variable names.
            output_path: Output file path.
            
        Returns:
            Path to generated plot file.
        """
        with log_operation("Creating time series plot", self.logger.name):
            if output_path is None:
                output_path = f"anomaly_timeseries_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            
            # Create subplots
            fig = make_subplots(
                rows=len(anomaly_vars),
                cols=1,
                subplot_titles=anomaly_vars,
                shared_xaxes=True
            )
            
            for i, var in enumerate(anomaly_vars, 1):
                if isinstance(data, xr.Dataset):
                    if var in data.data_vars and 'time' in data[var].dims:
                        time_data = data[var]
                        x_values = time_data.time.values
                        y_values = time_data.values
                        
                        # Add main time series
                        fig.add_trace(
                            go.Scatter(
                                x=x_values,
                                y=y_values,
                                mode='lines',
                                name=var,
                                line=dict(color='blue')
                            ),
                            row=i, col=1
                        )
                        
                        # Highlight anomalies
                        anomaly_indicator = var.replace('_score', '')
                        if anomaly_indicator in data.data_vars:
                            anomaly_mask = data[anomaly_indicator].values
                            anomaly_x = x_values[anomaly_mask]
                            anomaly_y = y_values[anomaly_mask]
                            
                            fig.add_trace(
                                go.Scatter(
                                    x=anomaly_x,
                                    y=anomaly_y,
                                    mode='markers',
                                    name=f'{var} Anomalies',
                                    marker=dict(color='red', size=8)
                                ),
                                row=i, col=1
                            )
                
                elif isinstance(data, pd.DataFrame):
                    if var in data.columns:
                        fig.add_trace(
                            go.Scatter(
                                x=data.index,
                                y=data[var],
                                mode='lines',
                                name=var,
                                line=dict(color='blue')
                            ),
                            row=i, col=1
                        )
                        
                        # Highlight anomalies
                        anomaly_col = var.replace('_score', '')
                        if anomaly_col in data.columns:
                            anomaly_mask = data[anomaly_col].astype(bool)
                            anomaly_data = data[anomaly_mask]
                            
                            fig.add_trace(
                                go.Scatter(
                                    x=anomaly_data.index,
                                    y=anomaly_data[var],
                                    mode='markers',
                                    name=f'{var} Anomalies',
                                    marker=dict(color='red', size=8)
                                ),
                                row=i, col=1
                            )
            
            # Update layout
            fig.update_layout(
                title='Climate Anomaly Time Series',
                height=300 * len(anomaly_vars),
                showlegend=True
            )
            
            # Save plot
            fig.write_html(output_path)
            self.logger.info(f"Time series plot saved to {output_path}")
            
            return output_path
    
    def create_summary_dashboard(self, alerts: List[Alert],
                               output_path: Optional[str] = None) -> str:
        """Create summary dashboard of alerts.
        
        Args:
            alerts: List of alerts to visualize.
            output_path: Output file path.
            
        Returns:
            Path to generated dashboard file.
        """
        with log_operation("Creating summary dashboard", self.logger.name):
            if output_path is None:
                output_path = f"alert_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            
            # Convert alerts to DataFrame
            alert_data = []
            for alert in alerts:
                alert_data.append({
                    'timestamp': alert.timestamp,
                    'severity': alert.severity,
                    'title': alert.title,
                    'variable': alert.metadata.get('variable', 'Unknown'),
                    'location': alert.metadata.get('location', 'Global'),
                    'anomaly_score': alert.metadata.get('anomaly_score', 0.0)
                })
            
            df = pd.DataFrame(alert_data)
            
            if df.empty:
                # Create empty dashboard
                fig = go.Figure()
                fig.add_annotation(
                    text="No alerts to display",
                    xref="paper", yref="paper",
                    x=0.5, y=0.5, xanchor='center', yanchor='middle',
                    showarrow=False, font=dict(size=20)
                )
            else:
                # Create subplots
                fig = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=[
                        'Alerts by Severity',
                        'Alerts Over Time',
                        'Alerts by Variable',
                        'Anomaly Score Distribution'
                    ],
                    specs=[
                        [{'type': 'pie'}, {'type': 'scatter'}],
                        [{'type': 'bar'}, {'type': 'histogram'}]
                    ]
                )
                
                # Severity distribution
                severity_counts = df['severity'].value_counts()
                fig.add_trace(
                    go.Pie(
                        labels=severity_counts.index,
                        values=severity_counts.values,
                        name="Severity"
                    ),
                    row=1, col=1
                )
                
                # Alerts over time
                df_time = df.set_index('timestamp').resample('D').size()
                fig.add_trace(
                    go.Scatter(
                        x=df_time.index,
                        y=df_time.values,
                        mode='lines+markers',
                        name="Daily Alerts"
                    ),
                    row=1, col=2
                )
                
                # Alerts by variable
                variable_counts = df['variable'].value_counts()
                fig.add_trace(
                    go.Bar(
                        x=variable_counts.index,
                        y=variable_counts.values,
                        name="Variables"
                    ),
                    row=2, col=1
                )
                
                # Anomaly score distribution
                fig.add_trace(
                    go.Histogram(
                        x=df['anomaly_score'],
                        nbinsx=20,
                        name="Anomaly Scores"
                    ),
                    row=2, col=2
                )
            
            # Update layout
            fig.update_layout(
                title='Climate Anomaly Alert Dashboard',
                height=800,
                showlegend=False
            )
            
            # Save dashboard
            fig.write_html(output_path)
            self.logger.info(f"Alert dashboard saved to {output_path}")
            
            return output_path


class AlertSystem:
    """Main alert system for managing and sending alerts."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize alert system.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or get_config().get('alerts', {})
        self.logger = get_logger("cad.alerts")
        
        # Initialize channels
        self.channels: Dict[str, AlertChannel] = {}
        self._initialize_channels()
        
        # Initialize visualizer
        self.visualizer = AlertVisualizer(self.config.get('visualization', {}))
        
        # Alert history
        self.alert_history: List[Alert] = []
    
    def _initialize_channels(self) -> None:
        """Initialize alert channels from configuration."""
        channels_config = self.config.get('channels', {})
        
        for channel_id, channel_config in channels_config.items():
            channel_type = channel_config.get('type')
            
            if channel_type == 'email':
                self.channels[channel_id] = EmailAlertChannel(channel_id, channel_config)
            elif channel_type == 'webhook':
                self.channels[channel_id] = WebhookAlertChannel(channel_id, channel_config)
            elif channel_type == 'slack':
                self.channels[channel_id] = SlackAlertChannel(channel_id, channel_config)
            else:
                self.logger.warning(f"Unknown channel type: {channel_type}")
    
    def create_alert_from_anomaly(self, anomaly_data: Union[pd.DataFrame, xr.Dataset],
                                 variable: str, anomaly_score: float,
                                 detection_method: str,
                                 recipients: Optional[List[str]] = None) -> Alert:
        """Create alert from detected anomaly.
        
        Args:
            anomaly_data: Data containing the anomaly.
            variable: Variable name with anomaly.
            anomaly_score: Anomaly score.
            detection_method: Method used for detection.
            recipients: Alert recipients.
            
        Returns:
            Created alert object.
        """
        # Generate alert ID
        alert_id = f"anomaly_{variable}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Determine severity based on anomaly score
        if anomaly_score > 0.9:
            severity = 'critical'
        elif anomaly_score > 0.7:
            severity = 'high'
        elif anomaly_score > 0.5:
            severity = 'medium'
        else:
            severity = 'low'
        
        # Create title and description
        title = f"Climate Anomaly Detected in {variable}"
        description = (
            f"An anomaly has been detected in the {variable} variable "
            f"with a score of {anomaly_score:.4f} using {detection_method} method."
        )
        
        # Get recipients
        if recipients is None:
            recipients = self.config.get('default_recipients', [])
        
        # Create metadata
        metadata = {
            'variable': variable,
            'anomaly_score': anomaly_score,
            'detection_method': detection_method,
            'confidence': min(anomaly_score, 1.0),
            'recommendations': self._get_recommendations(variable, anomaly_score)
        }
        
        # Add location information if available
        if isinstance(anomaly_data, xr.Dataset):
            if 'lat' in anomaly_data.dims and 'lon' in anomaly_data.dims:
                lat_range = (float(anomaly_data.lat.min()), float(anomaly_data.lat.max()))
                lon_range = (float(anomaly_data.lon.min()), float(anomaly_data.lon.max()))
                metadata['location'] = f"Lat: {lat_range}, Lon: {lon_range}"
        
        return Alert(
            alert_id=alert_id,
            title=title,
            description=description,
            severity=severity,
            recipients=recipients,
            metadata=metadata
        )
    
    def send_alert(self, alert: Alert, 
                  channels: Optional[List[str]] = None,
                  create_visualizations: bool = True) -> Dict[str, bool]:
        """Send alert through specified channels.
        
        Args:
            alert: Alert to send.
            channels: List of channel IDs to use. If None, uses all configured channels.
            create_visualizations: Whether to create and attach visualizations.
            
        Returns:
            Dictionary mapping channel IDs to success status.
        """
        with log_operation(f"Sending alert {alert.alert_id}", self.logger.name):
            if channels is None:
                channels = list(self.channels.keys())
            
            # Create visualizations if requested
            if create_visualizations:
                self._create_alert_visualizations(alert)
            
            # Send through each channel
            results = {}
            for channel_id in channels:
                if channel_id in self.channels:
                    success = self.channels[channel_id].send_alert(alert)
                    results[channel_id] = success
                else:
                    self.logger.warning(f"Unknown channel: {channel_id}")
                    results[channel_id] = False
            
            # Add to history
            self.alert_history.append(alert)
            
            # Log results
            successful_channels = [ch for ch, success in results.items() if success]
            failed_channels = [ch for ch, success in results.items() if not success]
            
            if successful_channels:
                self.logger.info(f"Alert sent successfully via: {successful_channels}")
            if failed_channels:
                self.logger.error(f"Alert failed to send via: {failed_channels}")
            
            return results
    
    def _create_alert_visualizations(self, alert: Alert) -> None:
        """Create visualizations for alert.
        
        Args:
            alert: Alert object to create visualizations for.
        """
        try:
            # Create output directory
            viz_dir = Path(f"alert_visualizations/{alert.alert_id}")
            viz_dir.mkdir(parents=True, exist_ok=True)
            
            # Create summary dashboard
            dashboard_path = viz_dir / "dashboard.html"
            self.visualizer.create_summary_dashboard([alert], str(dashboard_path))
            alert.attachments.append(str(dashboard_path))
            
        except Exception as e:
            self.logger.warning(f"Failed to create visualizations for alert {alert.alert_id}: {e}")
    
    def _get_recommendations(self, variable: str, anomaly_score: float) -> str:
        """Get recommendations based on variable and anomaly score.
        
        Args:
            variable: Variable name.
            anomaly_score: Anomaly score.
            
        Returns:
            Recommendation text.
        """
        recommendations = {
            'temperature': {
                'high': 'Monitor for heat wave conditions. Check cooling systems and public health advisories.',
                'medium': 'Observe temperature trends. Prepare for potential extreme weather.',
                'low': 'Continue routine monitoring.'
            },
            'precipitation': {
                'high': 'Monitor for flood risks. Check drainage systems and issue weather warnings.',
                'medium': 'Watch for developing weather patterns. Prepare emergency response.',
                'low': 'Maintain standard weather monitoring.'
            },
            'pressure': {
                'high': 'Monitor for severe weather development. Issue storm warnings if necessary.',
                'medium': 'Track pressure changes for weather pattern shifts.',
                'low': 'Continue routine atmospheric monitoring.'
            }
        }
        
        # Determine severity category
        if anomaly_score > 0.7:
            severity_cat = 'high'
        elif anomaly_score > 0.5:
            severity_cat = 'medium'
        else:
            severity_cat = 'low'
        
        # Get variable-specific recommendations
        var_lower = variable.lower()
        for var_key in recommendations:
            if var_key in var_lower:
                return recommendations[var_key][severity_cat]
        
        # Default recommendations
        default_recs = {
            'high': 'Immediate investigation required. Implement emergency protocols.',
            'medium': 'Enhanced monitoring recommended. Prepare response measures.',
            'low': 'Continue standard monitoring procedures.'
        }
        
        return default_recs[severity_cat]
    
    def get_alert_history(self, 
                         start_date: Optional[datetime] = None,
                         end_date: Optional[datetime] = None,
                         severity: Optional[str] = None) -> List[Alert]:
        """Get alert history with optional filtering.
        
        Args:
            start_date: Start date for filtering.
            end_date: End date for filtering.
            severity: Severity level for filtering.
            
        Returns:
            Filtered list of alerts.
        """
        filtered_alerts = self.alert_history.copy()
        
        if start_date:
            filtered_alerts = [a for a in filtered_alerts if a.timestamp >= start_date]
        
        if end_date:
            filtered_alerts = [a for a in filtered_alerts if a.timestamp <= end_date]
        
        if severity:
            filtered_alerts = [a for a in filtered_alerts if a.severity == severity]
        
        return filtered_alerts
    
    def create_alert_report(self, 
                          start_date: Optional[datetime] = None,
                          end_date: Optional[datetime] = None,
                          output_path: Optional[str] = None) -> str:
        """Create comprehensive alert report.
        
        Args:
            start_date: Start date for report.
            end_date: End date for report.
            output_path: Output file path.
            
        Returns:
            Path to generated report.
        """
        alerts = self.get_alert_history(start_date, end_date)
        
        if output_path is None:
            output_path = f"alert_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        return self.visualizer.create_summary_dashboard(alerts, output_path)


# Convenience functions
def create_alert_system(config: Optional[Dict[str, Any]] = None) -> AlertSystem:
    """Create an alert system.
    
    Args:
        config: Configuration dictionary.
        
    Returns:
        Configured alert system.
    """
    return AlertSystem(config)


def send_anomaly_alert(anomaly_data: Union[pd.DataFrame, xr.Dataset],
                      variable: str, anomaly_score: float,
                      detection_method: str,
                      recipients: List[str],
                      **config) -> Dict[str, bool]:
    """Quick function to send anomaly alert.
    
    Args:
        anomaly_data: Data with anomaly.
        variable: Variable name.
        anomaly_score: Anomaly score.
        detection_method: Detection method.
        recipients: Alert recipients.
        **config: Additional configuration.
        
    Returns:
        Dictionary of channel send results.
    """
    alert_system = AlertSystem(config)
    alert = alert_system.create_alert_from_anomaly(
        anomaly_data, variable, anomaly_score, detection_method, recipients
    )
    return alert_system.send_alert(alert)