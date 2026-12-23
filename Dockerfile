FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     SOE_PROV_LOG_PATH=/var/lib/soe/prov_ledger.jsonl

WORKDIR /app

RUN pip install --no-cache-dir     fastapi uvicorn[standard] pydantic numpy scikit-learn pyshacl rdflib psycopg[binary]

COPY soe_core ./soe_core
COPY soe_service ./soe_service

RUN useradd -m -u 10001 soeuser &&     mkdir -p /var/lib/soe &&     chown -R soeuser:soeuser /app /var/lib/soe

USER soeuser
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3   CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"

CMD ["uvicorn", "soe_service.app:app", "--host", "0.0.0.0", "--port", "8080"]
