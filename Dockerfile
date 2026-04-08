FROM python:3.11-slim

WORKDIR /app

# Install dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Validate openenv.yaml is present
RUN python -c "import yaml; yaml.safe_load(open('openenv.yaml'))"

EXPOSE 7860
ENV PYTHONPATH=/app

# Start API server for validator ping/step calls
CMD ["python", "main.py"]
