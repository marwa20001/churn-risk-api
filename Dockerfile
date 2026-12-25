FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY churnapi ./churnapi
# Train at build time so the image is self-contained (downloads the public dataset).
RUN python -m churnapi.train --data data/raw/Telco-Customer-Churn.csv
EXPOSE 8000
CMD ["uvicorn", "churnapi.api:app", "--host", "0.0.0.0", "--port", "8000"]
