FROM python:3.11-slim
WORKDIR /app
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY sentinel sentinel
COPY artifacts artifacts
COPY docs docs
RUN useradd --create-home --uid 10001 sentinel
USER sentinel
EXPOSE 8000
CMD ["uvicorn","sentinel.api:app","--host","0.0.0.0","--port","8000"]
