FROM python:3.11-slim

WORKDIR /app

COPY frontend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY frontend/app.py /app/frontend/app.py

EXPOSE 8501

CMD ["streamlit", "run", "/app/frontend/app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
