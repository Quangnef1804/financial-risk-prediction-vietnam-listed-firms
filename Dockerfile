# Image phuc vu API du bao rui ro tai chinh (chi serving, khong training).
FROM python:3.11-slim

# libgomp1: runtime OpenMP ma xgboost can tren ban slim.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cai dependency truoc de tan dung layer cache khi chi doi code.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Code API + artifact phuc vu (model da hieu chuan + serving config).
# Khong copy Data/, script training, hay output EDA -> image gon.
COPY src/api ./src/api
COPY src/output/models/xgboost_calibrated_model.pkl ./src/output/models/
COPY src/output/models/serving_config.json ./src/output/models/

EXPOSE 8000

# Kiem tra suc khoe qua endpoint /health (khong can curl).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["uvicorn", "api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
