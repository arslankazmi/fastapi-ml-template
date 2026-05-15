FROM python:3.12-slim

# Install uv from the official distroless image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency manifests first — Docker layer cache benefits
COPY pyproject.toml uv.lock* ./

# Create virtual environment and install all dependencies (including ml extras)
RUN uv sync --frozen --no-dev --extra ml

# Copy application source
COPY app/ ./app/
COPY src/ ./src/

EXPOSE 8000

# Start with `fastapi run` — wraps uvicorn with sensible defaults
CMD ["uv", "run", "fastapi", "run", "app/main.py", "--host", "0.0.0.0", "--port", "8000"]
