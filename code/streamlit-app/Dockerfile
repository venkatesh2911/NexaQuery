# Build from repository root:
#   docker build -f code/streamlit-app/Dockerfile -t nexaquery-ui:staging .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY code/streamlit-app/requirements.txt ./code/streamlit-app/requirements.txt
RUN pip install --no-cache-dir -r code/streamlit-app/requirements.txt

COPY code/__init__.py ./code/__init__.py
COPY code/streamlit-app/*.py ./code/streamlit-app/
COPY code/streamlit-app/images/ ./code/streamlit-app/images/
COPY code/local_runtime/*.py ./code/local_runtime/
COPY code/lambdas/invoke-lambda/*.py ./code/lambdas/invoke-lambda/
COPY code/lambdas/action-lambda/athena_guard.py ./code/lambdas/action-lambda/athena_guard.py
COPY evaluation/dataset_validator.py ./evaluation/dataset_validator.py
COPY assets/knowledgebase_data_source/ec2_dg.zip ./assets/knowledgebase_data_source/ec2_dg.zip
COPY assets/data_query_data_source/ec2_pricing/ec2_pricing_762.csv \
     assets/data_query_data_source/ec2_pricing/ec2_pricing_refreshed.csv \
     assets/data_query_data_source/ec2_pricing/active_manifest.json \
     ./assets/data_query_data_source/ec2_pricing/

RUN groupadd -g 1001 nexaquery && useradd -u 1001 -g 1001 -M -s /sbin/nologin nexaquery
USER 1001

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2)"]

ENTRYPOINT ["streamlit", "run", "code/streamlit-app/app.py", "--server.headless", "true", "--server.address", "0.0.0.0", "--server.port", "8501", "--browser.gatherUsageStats", "false"]
