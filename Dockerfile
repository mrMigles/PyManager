FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DATA_DIR=/srv/pymanager
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY saas/ ./saas/
CMD ["python", "-m", "saas"]
