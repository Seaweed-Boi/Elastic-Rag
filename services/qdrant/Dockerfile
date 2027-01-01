# Keep in step with qdrant-client in services/retriever_service/requirements.txt and
# services/api_gateway/requirements.txt
FROM qdrant/qdrant:v1.20.4

USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Stay root (the official image's default) so Qdrant can write to its root-owned
# storage volume and to /qdrant/snapshots
