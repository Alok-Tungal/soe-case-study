FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn pydantic

COPY soe_core /app/soe_core
COPY soe_service /app/soe_service

ENV SOE_OA_AUTO_APPROVE_CAP_USD=500.0
EXPOSE 8080
CMD ["uvicorn", "soe_service.app:app", "--host", "0.0.0.0", "--port", "8080"]
