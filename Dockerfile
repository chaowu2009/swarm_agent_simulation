# Works on ARM64 (Snapdragon, Apple silicon) and x86-64: Docker picks the right base image.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ilab_agents ilab_agents
COPY ugv_sim ugv_sim
COPY web web
RUN useradd --no-create-home robot
USER robot
ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "ugv_sim.server"]
