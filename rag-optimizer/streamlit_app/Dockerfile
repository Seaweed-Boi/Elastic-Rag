FROM python:3.11-slim

WORKDIR /app

COPY . /app

RUN --mount=type=cache,target=/root/.cache/pip pip install streamlit==1.68.0 requests==2.34.2

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
