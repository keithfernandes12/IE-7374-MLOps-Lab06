FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit/ .streamlit/
COPY *.py ./
COPY views/ views/
COPY sample_data/ sample_data/

# Run as a non-root user
RUN useradd --create-home appuser
USER appuser

# Overridden by docker-compose.yaml, where the API is reachable as http://api:8000
ENV API_URL=http://127.0.0.1:8000
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2)"
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
