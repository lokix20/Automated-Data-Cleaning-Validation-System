FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Install minimal OS build deps if needed, clean up cache
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run tests during build or allow CLI / API invocation at runtime
RUN mkdir -p /app/results

ENTRYPOINT ["python", "pipeline.py"]
CMD ["--input", "data/hr_dataset.csv", "--output", "results/"]
