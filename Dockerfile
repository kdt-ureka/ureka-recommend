FROM python:3.12-slim AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt ./
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir --require-hashes -r requirements.txt

FROM dependencies AS test
COPY requirements-dev.txt ./
RUN python -m venv /opt/test-venv && /opt/test-venv/bin/pip install --no-cache-dir --require-hashes -r requirements-dev.txt
COPY pyproject.toml ./
COPY app ./app
COPY tests ./tests
RUN /opt/test-venv/bin/ruff check . && /opt/test-venv/bin/ruff format --check . && /opt/test-venv/bin/python -m pytest -q

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH"
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home app
WORKDIR /app
COPY --from=test /opt/venv /opt/venv
# 소스 권한이 600이면 10001 사용자가 못 읽는다. 스프링 서비스 Dockerfile과 같게 소유자를 넘긴다.
COPY --from=test --chown=10001:10001 /app/app ./app
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
