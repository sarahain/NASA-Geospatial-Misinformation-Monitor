FROM python:3.11-slim
WORKDIR /app
COPY requirements-core.txt .
RUN pip install --no-cache-dir -r requirements-core.txt && python -m spacy download en_core_web_sm
COPY . .
ENV PYTHONUNBUFFERED=1 NLP_DEVICE=cpu
EXPOSE 8501
HEALTHCHECK CMD python src/healthcheck.py --offline --json > /dev/null || exit 1
CMD ["streamlit", "run", "app.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]
