FROM qdrant/qdrant:latest

USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Stay root (the official image's default) so Qdrant can write to its root-owned
# storage volume and to /qdrant/snapshots
