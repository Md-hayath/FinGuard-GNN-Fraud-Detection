# Runs the Streamlit dashboard. Mount ./data and ./artifacts at run time
# (train + predict on the host first):
#   docker build -t finguard .
#   docker run -p 8501:8501 -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" finguard
FROM python:3.12-slim

RUN pip install --no-cache-dir uv
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

EXPOSE 8501
CMD ["uv", "run", "--frozen", "--no-dev", "streamlit", "run", "src/finguard/dashboard.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
