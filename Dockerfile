# Use slim Python base image for a lightweight container
FROM python:3.11-slim

# Install minimal system dependencies
RUN apt-get update && apt-get install -y build-essential git && rm -rf /var/lib/apt/lists/*

# Set workdir inside container
WORKDIR /app

# Copy dependency file first for better caching
COPY requirements.txt ./

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Default command runs the demo script
CMD ["python", "app/main.py"]
