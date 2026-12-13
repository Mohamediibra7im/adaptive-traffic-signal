# Python backend (FastAPI + SUMO + trained agents) for the SignalMind website.
# Works on Hugging Face Spaces (Docker SDK, port 7860), Render, Railway, Fly.io or any Docker host.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=7860
WORKDIR /app

# CPU-only PyTorch keeps the image small; the rest comes from requirements.txt (SUMO ships as a pip wheel)
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY main.py ./
COPY traffic_rl ./traffic_rl
COPY models ./models
COPY results ./results

# Hugging Face Spaces runs containers as a non-root user
RUN useradd -m -u 1000 app && chown -R app /app
USER app

EXPOSE 7860
CMD ["sh", "-c", "python main.py serve --port ${PORT}"]
