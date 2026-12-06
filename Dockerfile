FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY forensics ./forensics
COPY app ./app
COPY data ./data
COPY run_forensics.py .
ENV FORENSICS_API_KEY=demo-key-change-me
ENV CLIENT_PACK=data/bluebird-travel
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
