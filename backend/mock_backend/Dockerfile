# Mock backend image (label: MOCK) — used by later Kubernetes phases (task 6.1).
# Build from the repo root:
#   podman build -f backend/mock_backend/Dockerfile -t aiat/mock-backend:0.1.0 .
FROM python:3.12-slim

WORKDIR /app

# Pinned to the versions used by the host venv (see requirements.txt).
RUN pip install --no-cache-dir fastapi==0.165.0 uvicorn==0.55.0

COPY backend/mock_backend/app.py ./app.py

# Non-root runtime user; the app needs no writes outside its process.
RUN useradd --create-home --uid 10001 mockuser
USER mockuser

# Inside the container 0.0.0.0 is correct; the host publishing side
# (-p 127.0.0.1:...) or the Kubernetes Service keeps it off the network.
EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
