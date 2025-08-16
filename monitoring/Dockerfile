FROM python:3.9-alpine

WORKDIR /app

# Install system dependencies
RUN apk add --no-cache gcc musl-dev linux-headers

# Install Python dependencies
COPY monitoring/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the exporter script
COPY monitoring/exporter.py .

# Expose the metrics port
EXPOSE 8001

# Run the exporter
CMD ["uvicorn", "exporter:app", "--host", "0.0.0.0", "--port", "8001"]
