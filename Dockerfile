FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts/ scripts/
COPY web/ web/
COPY reports/ reports/
COPY deployment/ deployment/
EXPOSE 8175
HEALTHCHECK --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8175/health')"
CMD ["python", "scripts/app.py", "--host", "0.0.0.0"]
