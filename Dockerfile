# BlogForge as a container: works on Hugging Face Spaces (Docker SDK),
# Render, Railway, Fly.io or any VM.
#   docker build -t blogforge .
#   docker run -p 8501:8501 --env-file .env blogforge
FROM python:3.13-slim

# DejaVu: Unicode font for the PDF export.
RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY blogforge ./blogforge
COPY ui ./ui
COPY frontend.py .

# Run as a non-root user; outputs/, logs/ and .cache/ are created at runtime.
RUN useradd --create-home app && chown -R app /app
USER app

ENV PORT=8501
EXPOSE 8501
CMD streamlit run frontend.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true
