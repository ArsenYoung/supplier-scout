FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY app/ ./app/
COPY experiments/source_text_cleaning/ ./experiments/source_text_cleaning/
RUN python -m pip install --no-cache-dir .

EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8080}\" --workers 1"]
