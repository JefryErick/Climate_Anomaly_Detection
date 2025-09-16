# Multi-stage Dockerfile for Climate Anomaly Detector
# Optimized for production deployment with minimal image size

# Build stage
FROM python:3.9-slim as builder

# Set build arguments
ARG BUILD_DATE
ARG VCS_REF
ARG VERSION

# Add metadata
LABEL maintainer="Climate Research Team <climate-team@yourorg.com>" \
      org.label-schema.build-date=$BUILD_DATE \
      org.label-schema.name="climate-anomaly-detector" \
      org.label-schema.description="Scalable ML framework for climate anomaly detection" \
      org.label-schema.url="https://github.com/your-org/climate-anomaly-detector" \
      org.label-schema.vcs-ref=$VCS_REF \
      org.label-schema.vcs-url="https://github.com/your-org/climate-anomaly-detector" \
      org.label-schema.vendor="Your Organization" \
      org.label-schema.version=$VERSION \
      org.label-schema.schema-version="1.0"

# Install system dependencies for building
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    gfortran \
    libopenblas-dev \
    liblapack-dev \
    libhdf5-dev \
    pkg-config \
    curl \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Create virtual environment and install dependencies
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip and install dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Install the package
RUN pip install --no-cache-dir -e .

# Production stage
FROM python:3.9-slim as production

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    libopenblas0 \
    liblapack3 \
    libhdf5-103 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user for security
RUN groupadd -r climate && useradd -r -g climate climate

# Set working directory
WORKDIR /app

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY --from=builder /app /app

# Create necessary directories
RUN mkdir -p /app/data/{raw,processed,results} \
             /app/logs \
             /app/models \
             /app/cache \
             /app/experiments/results && \
    chown -R climate:climate /app

# Copy configuration files
COPY config/ /app/config/

# Set environment variables
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "from climate_anomaly_detector.main import ClimateAnomalyDetectorApp; app = ClimateAnomalyDetectorApp(); print('Health check passed')" || exit 1

# Switch to non-root user
USER climate

# Expose ports
EXPOSE 8000 9090

# Default command
CMD ["python", "-m", "climate_anomaly_detector.api"]

# Development stage (for local development)
FROM production as development

# Switch back to root for development tools installation
USER root

# Install development dependencies
RUN pip install --no-cache-dir \
    jupyter \
    jupyterlab \
    pytest \
    pytest-cov \
    black \
    flake8 \
    isort \
    pre-commit \
    ipython

# Install additional development tools
RUN apt-get update && apt-get install -y \
    vim \
    htop \
    tree \
    && rm -rf /var/lib/apt/lists/*

# Create Jupyter config
RUN mkdir -p /home/climate/.jupyter
COPY docker/jupyter_notebook_config.py /home/climate/.jupyter/

# Set ownership
RUN chown -R climate:climate /home/climate

# Switch back to climate user
USER climate

# Expose Jupyter port
EXPOSE 8888

# Development command
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

# Spark worker stage (for distributed processing)
FROM production as spark-worker

# Switch to root for Java installation
USER root

# Install Java (required for Spark)
RUN apt-get update && apt-get install -y \
    openjdk-11-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# Set Java environment
ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64

# Install Spark
ENV SPARK_VERSION=3.4.0
ENV HADOOP_VERSION=3
RUN wget -q https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz && \
    tar -xzf spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz && \
    mv spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION} /opt/spark && \
    rm spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz

# Set Spark environment
ENV SPARK_HOME=/opt/spark
ENV PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin
ENV PYSPARK_PYTHON=/opt/venv/bin/python

# Copy Spark configuration
COPY docker/spark-defaults.conf /opt/spark/conf/

# Set ownership
RUN chown -R climate:climate /opt/spark

# Switch back to climate user
USER climate

# Expose Spark ports
EXPOSE 7077 8080 8081 4040

# Spark worker command
CMD ["/opt/spark/bin/spark-class", "org.apache.spark.deploy.worker.Worker", "spark://spark-master:7077"]

# API server stage (optimized for web serving)
FROM production as api-server

# Install additional dependencies for API
RUN pip install --no-cache-dir \
    uvicorn[standard] \
    gunicorn

# Copy API-specific configuration
COPY docker/gunicorn.conf.py /app/

# Expose API port
EXPOSE 8000

# API server command with Gunicorn
CMD ["gunicorn", "climate_anomaly_detector.api:app", "-c", "gunicorn.conf.py"]

# Streaming processor stage (for Kafka processing)
FROM production as streaming-processor

# Install Kafka Python client
RUN pip install --no-cache-dir kafka-python

# Copy streaming configuration
COPY config/streaming.yaml /app/config/

# Streaming processor command
CMD ["python", "-m", "climate_anomaly_detector.distributed.streaming"]

# Scheduler stage (for batch processing)
FROM production as scheduler

# Install cron
USER root
RUN apt-get update && apt-get install -y cron && rm -rf /var/lib/apt/lists/*

# Copy crontab
COPY docker/crontab /etc/cron.d/climate-detector
RUN chmod 0644 /etc/cron.d/climate-detector && crontab /etc/cron.d/climate-detector

# Create log file
RUN touch /var/log/cron.log && chown climate:climate /var/log/cron.log

# Switch back to climate user
USER climate

# Scheduler command
CMD ["cron", "-f"]

# All-in-one stage (for single-container deployment)
FROM production as all-in-one

# Switch to root for service installation
USER root

# Install supervisor for process management
RUN apt-get update && apt-get install -y supervisor && rm -rf /var/lib/apt/lists/*

# Copy supervisor configuration
COPY docker/supervisord.conf /etc/supervisor/conf.d/supervisord.conf

# Create supervisor log directory
RUN mkdir -p /var/log/supervisor && chown -R climate:climate /var/log/supervisor

# Switch back to climate user
USER climate

# Expose all ports
EXPOSE 8000 8888 9090

# All-in-one command
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf"]

# Build information
ARG BUILD_DATE
ARG VCS_REF
LABEL org.label-schema.build-date=$BUILD_DATE \
      org.label-schema.vcs-ref=$VCS_REF