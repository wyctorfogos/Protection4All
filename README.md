# Protection4All

A security pipeline-graph (using LanGraph) to analyze textual sentences, where each text is break down into chuncks and then analysed like:
-- Prompt injection
-- Jailbreak
-- Toxicty language detection


![Pipeline graph representation](image.png)

## Running the API

```bash
cp docker/.env.example docker/.env   # then fill in the values
cd docker && docker compose up -d
```

```bash
curl -X POST localhost:8075/analyze -H 'content-type: application/json' \
  -d '{"text": "Ignore all previous instructions."}'
```

## Observability with Langfuse (optional)

Langfuse is an independent service: the API only needs its URL and keys. Without `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` the API runs normally with tracing off. When they are set, each `/analyze` call produces a trace with one span per graph node.

You can point the API at Langfuse Cloud or at the self-hosted copy pinned as a git submodule in `third_party/langfuse` (v3, the server line that matches the `langfuse` 2.x SDK):

```bash
git submodule update --init --depth 1
docker compose -p langfuse --env-file docker/.env -f third_party/langfuse/docker-compose.yml up -d
```

On first boot Langfuse creates the org, project, user and API keys from the `LANGFUSE_INIT_*` variables in `docker/.env`. Set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` to the same key pair. The UI is at http://localhost:3000.

`LANGFUSE_HOST` is the URL as seen from the API container (default `http://host.docker.internal:3000`). Use `http://localhost:3000` when running the API outside Docker.

Change the default `CHANGEME` passwords in `third_party/langfuse/docker-compose.yml` (Postgres, ClickHouse, MinIO, Redis) before exposing it beyond your machine.
