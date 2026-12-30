FROM python:3.11-slim

WORKDIR /locust

COPY . /locust

# Install Locust
RUN --mount=type=cache,target=/root/.cache/pip pip install locust==2.48.0

EXPOSE 8089

CMD ["locust", "-f", "locustfile.py", "--web-host", "0.0.0.0"]
