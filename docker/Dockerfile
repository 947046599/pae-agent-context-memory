FROM node:22-bookworm-slim AS agentbuild

WORKDIR /src
COPY frontend/agent/package.json frontend/agent/package-lock.json frontend/agent/vite.config.js ./
COPY frontend/agent/src ./src
RUN npm ci && npm run build

FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PAE_ROOT=/app \
    PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
    PIP_TRUSTED_HOST=mirrors.aliyun.com \
    API_BASE_URL=http://127.0.0.1:8000 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=3000

COPY frontend/requirements.txt /app/frontend/requirements.txt
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/frontend/requirements.txt -r /app/backend/requirements.txt

COPY frontend /app/frontend
COPY backend /app/backend
COPY skills /app/skills
COPY --from=agentbuild /src/dist/agent.bundle.js /app/frontend/agent/dist/agent.bundle.js
COPY --from=agentbuild /src/dist/agent.bundle.js /opt/pae/agent.bundle.js
COPY docker/start.sh /usr/local/bin/pae-start
RUN chmod +x /usr/local/bin/pae-start

EXPOSE 3000
ENTRYPOINT ["/usr/local/bin/pae-start"]
