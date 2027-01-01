# Elastic RAG

A high-performance **Retrieval-Augmented Generation (RAG)** system with microservices architecture, Redis-based message queuing, and built-in monitoring using Prometheus and load testing with Locust.

## 🚀 Features

- **Microservices Architecture**: Modular design with independent services (API Gateway, Encoder, Retriever, LLM Generator)
- **Vector Search**: Qdrant-powered semantic search for document retrieval, reranked by a cross-encoder for relevance
- **Documents API**: Add, replace and delete documents while the system runs (`PUT /documents/<name>`), no reload needed
- **Streamed answers**: `/query/stream` sends the answer as it is written (server-sent events), so text appears in tens of milliseconds instead of after the whole answer
- **Message Queue**: Redis-based asynchronous job processing
- **Elastic LLM workers**: Scale with `docker compose up --scale llm_generator=N`, even under load. Workers share one queue, register themselves, and pick up each other's jobs if one dies
- **Monitoring**: Real-time metrics collection with Prometheus
- **Load Testing**: Locust integration for performance testing
- **Containerized**: Full Docker Compose orchestration

## 📋 Architecture

```
Client
  │  POST /query
  ▼
API Gateway ──▶ Encoder ──▶ Retriever ──▶ LLM workers (any number) ──▶ Mock LLM or a real LLM API
  ▲             (vector)    (Qdrant, then │ (share one queue)
  │                          reranking)   │
  └──────────────────── answer, via Redis ┘
```

The retriever takes the 10 chunks closest to the question from Qdrant, has the encoder's
reranker score each one against the question, and gives the LLM the best 3 (see
[Reranking](#reranking)).

Every arrow between services is a Redis queue. All LLM workers pull from one shared
queue, so a worker takes a job only when it has a free slot: a busy or slow worker is
never sent more than it can handle, and a new worker starts helping as soon as it is up.
Each worker registers itself with a heartbeat; the gateway returns `503` if none is
alive. If any stage fails, the gateway returns the error straight away.

Jobs survive a worker crash: a worker keeps the jobs it is on in its own "processing"
list. It puts them back in the queue when it restarts, and if it never comes back, the
other LLM workers put them back once its heartbeats stop (after 10 seconds). A worker
that is stopped or scaled down finishes its jobs first. Each job carries a deadline, the
gateway's timeout, and every stage drops jobs past it, so no work is spent on requests
nobody is waiting for.

Each stage works on many jobs at once. Every LLM worker runs `LLM_CONCURRENCY` jobs in
parallel and the retriever `RETRIEVER_CONCURRENCY`. The encoder embeds everything
waiting in its queue, up to `ENCODER_BATCH_SIZE` queries, in one batch. Results go to a
reply list named in each job, where one background task in the gateway hands them to
the waiting requests, so waiting costs no polling and no Redis connection per request.

## 🛠️ Prerequisites

- Docker & Docker Compose
- Python 3.11+ (for local development)
- 8GB+ RAM recommended

## 📦 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Seaweed-Boi/Elastic-Rag.git
cd Elastic-Rag
```

### 2. Start Services
```bash
docker compose up -d --build
```

This will start:
- **Redis** (port 6379) - Message queue
- **Qdrant** (port 6333) - Vector database
- **API Gateway** (port 8000) - Main entry point
- **Encoder Service** - Text encoding
- **Retriever Service** - Vector search
- **LLM Generator** (2 replicas by default) - Answer generation
- **Mock LLM** (port 8888) - Simulated LLM
- **Prometheus** (port 9090) - Metrics collection
- **Ingest** - One-shot job that loads `data/corpus.txt` if it changed, then exits

The first start is slow: the encoder downloads PyTorch, the embedding model and the
reranker.

All ports are published on `127.0.0.1` only. To reach the gateway from other machines,
remove the `127.0.0.1:` prefix from its `ports` entry in `docker-compose.yml`, but first
turn on API keys and rate limiting (see
[Authentication and Rate Limiting](#authentication-and-rate-limiting)). The other services
have no authentication at all: keep them on `127.0.0.1`.

### 3. Verify Services
```bash
docker compose ps
```

All services should show status `Up` and `healthy`. `ingest` should have exited with code 0 (`docker compose ps -a`).

#### Health checks
Each HTTP service has two endpoints. `/live` only says the process is up. `/ready` says
it can do its job right now, and lists what it checked. It answers `200` when every check
passes, `503` otherwise:

| Service | `/ready` checks |
|---------|-----------------|
| API gateway (`:8000`) | Redis answers; the task that delivers results is running |
| Encoder (`:8001`) | Redis answers; the embedding model has loaded; the queue worker is running |
| LLM workers | This container's queue worker is sending heartbeats; the mock LLM is up (a real LLM API isn't called, to avoid spending tokens) |

```bash
curl localhost:8000/ready
# {"status":"ok","service":"api_gateway","checks":{"redis":{"status":"ok"},"reply_listener":{"status":"ok"}}}
```

Compose uses `/ready` for its health checks, so a service shows as `healthy` only once it
can work. The encoder is allowed up to 10 minutes on the first start, to download its
model; ingestion waits for it.

### 4. Use Your Own Documents
Add documents through the gateway while everything runs: the body is the document's text
(UTF-8, paragraphs separated by blank lines), and the URL names it.
```bash
curl -X PUT --data-binary @notes.txt http://localhost:8000/documents/notes.txt
# {"name":"notes.txt","chunks":12,"status":"created"}

curl http://localhost:8000/documents                       # every document, with its chunk count
curl -X DELETE http://localhost:8000/documents/notes.txt   # remove it
```
Sending a document with a name that already exists replaces it (`"status":"replaced"`, or
`"unchanged"` if its text is the same). The answer to the next query already uses it. Names
may contain letters, digits, spaces, `.`, `-` and `_`, and documents may be up to 1 MiB
(`MAX_DOCUMENT_BYTES`). While one change is being made, another waits for it, or gets
`409` after 10 seconds. With API keys on, only keys in `ADMIN_API_KEYS` may change documents
(see [Authentication and Rate Limiting](#authentication-and-rate-limiting)).

The repo also includes a small sample corpus, `data/corpus.txt`, which the ingest job
loads on every start as the document `corpus.txt`. To change it, edit the file and run:
```bash
docker compose run --rm ingest
```
An unchanged corpus is left as it is, and documents added through the API stay. Deleting
`corpus.txt` through the API lasts only until the ingest job runs again.

If you change the embedding model, the ingest job embeds every document again, from the
text stored in Qdrant, into a new collection, then switches the `rag_collection` alias to
it in one step, so queries keep working meanwhile. Until it has run, document changes are
refused with `409`. To rebuild anyway, run `INGEST_FORCE=1 docker compose run --rm ingest`.

### 5. Use a Real LLM
By default, a mock LLM answers by quoting the most relevant retrieved passage (or a
canned answer if nothing relevant was found), so you can see retrieval working. To get real answers, copy `.env.example` to
`.env`, set `LLM_API_BASE`, `LLM_API_KEY` and `LLM_MODEL` for any OpenAI-compatible API, and
run `docker compose up -d` again. Retrieved text and questions are then sent to that API.

## 🎯 Usage

### Query the RAG System

**Using curl:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are microservices?"}'
```

**Using Python:**
```python
import requests

response = requests.post(
    "http://localhost:8000/query",
    json={"query": "What is caching?"}
)

print(response.json())
```

**Response Format:**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "answer": "Caching stores frequently accessed data...",
  "retrieved_docs": ["Caching stores frequently used data in fast storage..."],
  "sources": [
    {"text": "Caching stores frequently used data in fast storage...", "score": 0.6412,
     "rerank_score": 2.588, "document": "corpus.txt", "chunk": 5}
  ],
  "latency_ms": 267.4,
  "answered_by": "1768c411ba32"
}
```

`sources` are the passages the answer was based on, best match first. `score` is the
passage's cosine similarity to the question (1 is identical), and `rerank_score` the
reranker's score (higher is more relevant; `null` when reranking is off or failed).
`document` is the name of the document it comes from, and `chunk` is its position in
that document.
`retrieved_docs` holds the same passages' text only. `answered_by` is the LLM worker that
answered (its container's hostname).

With `API_KEYS` set, send a key: `-H "Authorization: Bearer <key>"` (or `-H "X-API-Key: <key>"`).

**Errors:** `401` missing or invalid API key, `429` rate limit reached (wait `Retry-After` seconds), `502` a pipeline stage failed (see `detail`), `503` Redis or all LLM workers are down, `504` timed out.

### Streamed Answers
`POST /query/stream` takes the same body as `/query`, and sends the answer while the LLM
writes it, as [server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events):
```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "What is caching?"}'
```
```
event: start
data: {"job_id": "...", "sources": [...], "answered_by": "f67f989f64fb"}

event: delta
data: {"text": "(mock) "}

event: delta
data: {"text": "From "}

...

event: done
data: {"job_id": "...", "answer": "(mock) From the documents: ...", "sources": [...], "latency_ms": 152.4, ...}
```
- `start` comes once the passages are found, with the same `sources` as `/query`.
- `delta` carries the next piece of the answer; join their `text` for the whole answer.
- `done` ends the stream with exactly what `/query` would have returned.
- `error` ends it instead, with a `status` (`502` or `504`, as for `/query`) and a `detail`.

Lines starting with `:` are keep-alive comments, sent when nothing else has been sent for
15 seconds; SSE clients ignore them. Refusals (`401`, `422`, `429`, `503`) come as ordinary
HTTP errors before the stream starts. If the client disconnects, the LLM worker stops
writing the answer, which with a real LLM stops spending tokens on it.

With a real LLM, streaming uses its API's streaming mode (`"stream": true`). The mock
sends its answer a word at a time, taking as long as `/query` in total; set
`MOCK_STREAM_WORD_SECONDS=0.05` to watch it being written.

### Chat UI
```bash
docker compose --profile ui up -d   # http://localhost:8501
```

Answers appear as they are written (from `/query/stream`). Each one shows the passages it
was based on (under **Sources**), its latency and the LLM worker that answered. The
sidebar shows whether the gateway is ready.

## 📊 Monitoring & Testing

### Unit Tests
```bash
pip install -r requirements-dev.txt
pytest
```

### Retrieval Quality
```bash
docker compose up -d                # uses the running encoder and Qdrant
pip install -r requirements-dev.txt
python eval/retrieval_benchmark.py
```
Measures how often retrieval finds the passage that answers a question, on Wikipedia
articles from [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0;
downloaded once into `eval/.cache`). It loads 40 of the dev set's 48 articles into a
temporary collection with the ingest job's code, searches with the retriever's code, and
deletes the collection afterwards. A question counts as answered if a retrieved chunk is
from the paragraph the question was written about and contains its answer. Questions
about the 8 articles left out have no answer in the collection: for those, the pipeline
should pass the LLM nothing. Options: `--chunk-chars`, `--k`, `--thresholds`, `--keep`
(reuse the collection), `--json` (save the results).

Add `--no-rerank` to rank by similarity alone. Results over 500 answerable and 200
unanswerable questions, with all-MiniLM-L6-v2 embeddings, 800-character chunks and 3
passages:

| Ranking | Top 1 | Top 3 | Top 10 | Retrieval time |
|---|---|---|---|---|
| Similarity alone | 58.4% | 77.6% | 89.8% | 2.4 ms |
| Reranked (the default) | 73.6% | 85.4% | 89.8% | 20 ms |

What the LLM is given, depending on the threshold:

| Setting | Answer in what the LLM gets | Answerable, got nothing | Unanswerable, got passages |
|---|---|---|---|
| Similarity alone, `SCORE_THRESHOLD=0.3` | 77.6% | 0.2% | 93.5% |
| Similarity alone, `SCORE_THRESHOLD=0.5` | 63.8% | 18.4% | 5.0% |
| Reranked, `RERANK_THRESHOLD=-6` | 83.8% | 4.0% | 13.0% |
| Reranked, `RERANK_THRESHOLD=-5` (default) | 83.0% | 5.2% | 7.5% |
| Reranked, `RERANK_THRESHOLD=-3` | 80.2% | 9.0% | 2.5% |

Similarity alone can't tell unrelated passages from relevant ones: at 0.3 it holds back
almost nothing, and at 0.5 it already drops a fifth of the real answers. The reranker's
score can: it passes passages for 7.5% of the questions the documents can't answer, while
finding more answers than before.

Other experiments (the same questions, ranked by similarity alone):

| Change | Top 1 | Top 3 | Cost |
|---|---|---|---|
| Whole paragraphs (`--chunk-chars 5000`) | 63.6% | 81.4% | Longer prompts: 3 passages of up to 4,000 characters |
| 1,200-character chunks | 62.4% | 80.4% | Longer prompts |
| 300-character chunks | 54.2% | 74.4% | |
| `BAAI/bge-small-en-v1.5` embeddings | 62.0% | 80.2% | Twice as slow to embed |
| bge-small and whole paragraphs | 68.4% | 83.0% | Both of the above |
| Reranking the top 20 with `cross-encoder/ms-marco-MiniLM-L6-v2` | 81.6% | 90.8% | About 250 ms of CPU per query |

### Prometheus Metrics

**Access Prometheus UI:**
```bash
open http://localhost:9090
```

**Key Metrics Queries:**

**Total Queries:**
```promql
api_gateway_queries_total
```

**Requests Per Second:**
```promql
rate(api_gateway_queries_total[30s])
```

**95th Percentile Latency:**
```promql
histogram_quantile(0.95, rate(api_gateway_query_latency_seconds_bucket[30s]))
```

**Average Latency:**
```promql
rate(api_gateway_query_latency_seconds_sum[30s]) / rate(api_gateway_query_latency_seconds_count[30s])
```

**Time to the first piece of a streamed answer (p95):**
```promql
histogram_quantile(0.95, rate(api_gateway_first_token_seconds_bucket[30s]))
```
Streamed queries count in `api_gateway_queries_total` like others, with one more status:
`cancelled`, when the client left before the end.

**Finding the bottleneck.** Every stage (`encoder`, `retriever`, `llm`) reports the same
metrics, so you can see where the time goes:

```promql
# Jobs per second by stage and outcome (done, failed, expired)
sum by (stage, outcome) (rate(rag_stage_jobs_total[30s]))

# Average time a job waited before each stage picked it up. The stage where this
# jumps is the bottleneck: give it more concurrency or more replicas.
sum by (stage) (rate(rag_job_age_at_pickup_seconds_sum[30s]))
  / sum by (stage) (rate(rag_job_age_at_pickup_seconds_count[30s]))

# Average time spent on one job (for the encoder: on one batch)
sum by (stage) (rate(rag_stage_duration_seconds_sum[30s]))
  / sum by (stage) (rate(rag_stage_duration_seconds_count[30s]))

# Jobs waiting in each queue, and the encoder's average batch size
rag_queue_length
rate(rag_encoder_batch_size_sum[30s]) / rate(rag_encoder_batch_size_count[30s])
```

### Grafana Dashboard
```bash
docker compose --profile dashboard up -d   # http://localhost:3000/d/elastic-rag
```
A ready-made dashboard over the metrics above, refreshed every 5 seconds:

- **Overview:** answered queries per second, share failed, p95 latency, live LLM workers, and queries in progress
- **Traffic:** queries by result, p50/p95/p99 latency, and the time to the first piece of streamed answers
- **Pipeline stages:** how long jobs wait before each stage (the bottleneck is where this jumps), time per job, jobs by outcome, queue lengths, encoder batch size, and reranking time and fallbacks
- **LLM workers and access:** answers per worker, and queries refused for a bad API key or the rate limit

Anyone who can open the page can view it. To change settings, sign in as `admin` with
`GRAFANA_ADMIN_PASSWORD` (default `admin`; set it in `.env` if others can reach Grafana).
The dashboard is provisioned from `rag-optimizer/grafana/dashboards/elastic-rag.json` and
can't be saved from the UI: to change it, edit a copy in Grafana and export its JSON over
that file. Grafana reloads the file within about 10 seconds.

### Load Testing from the Command Line
```bash
pip install httpx
python utils/load_tester.py --concurrency 200 --duration 30 --processes 4
```
It keeps that many clients sending queries for the given time, then reports throughput
and p50/p95/p99 latency. One process tops out at a few hundred requests per second, so
add processes until the throughput stops rising, or you are measuring the load tester.
With API keys on, add `--api-key <key>`, and turn the rate limit off for the test: all
the clients share one key, so they share its limit. Add `--stream` to use `/query/stream`;
it then also reports the time to the first piece of each answer.

### Load Testing with Locust

**1. Start Locust:**
```bash
docker compose --profile loadtest up -d
```

**2. Open the Locust UI:** http://localhost:8089

**3. Configure Test:**
- Number of users: `20`
- Spawn rate: `5` users/second
- Click "Start swarming"

**4. Monitor in Real-Time:**
- Watch metrics in Locust dashboard
- Query Prometheus for system metrics
- Observe performance under load

## 🔧 Configuration

### Environment Variables

Set these in `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_BASE` | empty (mock) | Base URL of an OpenAI-compatible API |
| `LLM_API_KEY` | empty | API key |
| `LLM_MODEL` | empty | Model name |
| `SCORE_THRESHOLD` | `0.3` | Minimum similarity for a chunk to be used, without reranking |
| `RERANK_MODEL` | `cross-encoder/ms-marco-TinyBERT-L2-v2` | Reranker; set it empty to turn reranking off |
| `RERANK_CANDIDATES` | `10` | Chunks taken from Qdrant for the reranker |
| `RERANK_THRESHOLD` | `-5` | Minimum reranker score for a chunk to be used |
| `INGEST_FORCE` | empty | Set to `1` to rebuild the collection even if the model hasn't changed |
| `MAX_DOCUMENT_BYTES` | `1048576` | Largest document `PUT /documents/<name>` accepts |
| `LLM_CONCURRENCY` | `4` | Jobs each LLM worker runs at once. Raise it as far as your LLM API's rate limit allows |
| `RETRIEVER_CONCURRENCY` | `4` | Jobs the retriever runs at once |
| `ENCODER_BATCH_SIZE` | `32` | Most queries the encoder embeds in one batch |
| `LLM_REPLICAS` | `2` | LLM workers started by `docker compose up` |
| `API_KEYS` | empty (no auth) | Comma-separated API keys accepted by the gateway |
| `ADMIN_API_KEYS` | empty | Keys that may also add, replace and delete documents |
| `RATE_LIMIT_PER_MINUTE` | `0` (no limit) | Queries each client may make in any 60 seconds |
| `CLIENT_API_KEY` | empty | The key the chat UI, Locust and `load_tester.py` send |
| `MOCK_STREAM_WORD_SECONDS` | empty | Seconds per word of the mock's streamed answers; empty takes as long as `/query` |

### Authentication and Rate Limiting

Both are off by default, so the stack works out of the box on localhost. Turn them on
before anyone else can reach the gateway, with a real LLM especially, since every query
spends API credits. Generate a key per client with `openssl rand -hex 32`, then in `.env`:

```bash
API_KEYS=<key for the chat UI>,<key for another client>   # comma-separated
ADMIN_API_KEYS=<key for whoever manages the documents>   # optional
RATE_LIMIT_PER_MINUTE=60                                  # queries per client in any 60 s
CLIENT_API_KEY=<key for the chat UI>                      # sent by the chat UI and Locust
```

Then `docker compose up -d` again. Clients send a key as `Authorization: Bearer <key>` or
`X-API-Key: <key>`; a missing or wrong key gets `401`. `/query` and `GET /documents` accept
a key of either kind. Adding, replacing and deleting documents needs a key from
`ADMIN_API_KEYS`; any other key gets `403`, so with no admin keys set nobody can change
documents through the API. `/live`, `/ready` and `/metrics` need no key, for health checks
and Prometheus. With neither `API_KEYS` nor `ADMIN_API_KEYS` set, everything is open,
document changes included.

The rate limit counts each client's queries over a sliding 60-second window. A client is
its API key, or its IP address when no keys are set; behind a proxy every client shares
the proxy's IP, so use keys there. Over the limit, the gateway answers `429` with a
`Retry-After` header, and refused queries don't count against the limit. Counts are kept
in Redis (as a hash of the key, never the key itself). The gateway's `/metrics` counts
refusals in `api_gateway_rejected_total{reason="unauthorized"|"forbidden"|"rate_limited"}`.
Document changes aren't rate limited.

To rotate a key, add the new one to `API_KEYS`, move clients to it, then remove the old one.

### Reranking
Similarity search compares the question's vector with each chunk's, computed separately,
which is fast but misses much of what makes a passage answer a question. So the retriever
takes `RERANK_CANDIDATES` (10) chunks from Qdrant, and the encoder's reranker, a
cross-encoder that reads the question and a passage together, scores each. The LLM gets
the best 3 that score at least `RERANK_THRESHOLD`. On the
[benchmark](#retrieval-quality) this puts the answer in those 3 for 85.4% of questions
instead of 77.6%, and stops most unrelated passages from reaching the LLM.

The default, `cross-encoder/ms-marco-TinyBERT-L2-v2` (about 18 MB), scores about 1,000
pairs a second on CPU, so it adds about 10 ms of CPU per query. The encoder scores
questions that arrive together in one batch. Measured with the mock LLM, throughput is the
same with and without it (the LLM stage is the limit), and one query's p95 latency is
about 10 ms higher. The encoder downloads it on first start and reports `loading` in
`/ready` until it has loaded.

If reranking fails, the retriever uses similarity alone, with `SCORE_THRESHOLD`, and logs
it once; `rag_rerank_fallbacks_total` counts those queries, and the dashboard shows them
under **Reranking**. To turn reranking off, set `RERANK_MODEL=` (empty) in `.env`.

`RERANK_THRESHOLD` trades answers for noise: lower it to miss fewer answers, raise it to
pass the LLM fewer unrelated passages (see the table in
[Retrieval Quality](#retrieval-quality)). It was chosen on SQuAD; check it against your
own documents with questions you know the answers to.

### Scaling Workers

Change the number of LLM workers at any time, even under load:
```bash
docker compose up -d --scale llm_generator=4 --no-recreate   # or set LLM_REPLICAS=4 in .env
```
New workers register themselves and start taking jobs as soon as they are up; Prometheus
finds them within 15 seconds. When scaling down, each removed worker finishes the jobs it
is on (it has up to 30 seconds) and unregisters; anything it couldn't finish goes back
in the queue for the others. `rag_llm_workers` on the gateway's `/metrics` shows how many
are alive.

Each worker runs `LLM_CONCURRENCY` jobs at once, so the pipeline can have
`replicas × LLM_CONCURRENCY` LLM calls in flight. With a real LLM API, keep that within
its rate limit.

## 📁 Project Structure

```
Elastic-Rag/
├── .github/workflows/ci.yml     # Unit tests and a full-stack smoke test
├── docker-compose.yml           # Main orchestration
├── data/
│   └── corpus.txt              # RAG knowledge base
├── services/
│   ├── api_gateway/           # Entry point service, documents API and ingest job
│   ├── encoder_service/       # Embedding and reranking
│   ├── retriever_service/     # Vector search, then reranking
│   ├── llm_generator/         # Answer generation workers
│   └── mock_llm/              # Simulated LLM
├── rag-optimizer/
│   ├── streamlit_app/         # Chat UI
│   ├── locust/
│   │   └── locustfile.py      # Load test scenarios
│   ├── prometheus/
│   │   └── prometheus.yml      # Metrics config
│   └── grafana/               # Dashboard and its provisioning
├── eval/
│   └── retrieval_benchmark.py # Retrieval quality on SQuAD
├── tests/                     # Unit tests
└── utils/
    └── load_tester.py         # Testing utilities
```

## 🐛 Troubleshooting

### Services Won't Start
```bash
# Check logs
docker compose logs -f [service_name]

# Rebuild containers
docker compose down
docker compose up -d --build
```

### A Service Stays `unhealthy`
```bash
# Its /ready response says which check fails
curl localhost:8000/ready   # gateway
curl localhost:8001/ready   # encoder
docker compose exec --index 1 llm_generator curl -s localhost:8000/ready   # each replica
```

### Redis Connection Issues
```bash
# Check Redis is running
docker compose ps redis

# Test connection
docker compose exec redis redis-cli ping
```

### Empty Responses
If answers say nothing relevant was found but the documents do cover the question, the
reranker may have scored every passage below `RERANK_THRESHOLD`. Lower it (e.g.
`RERANK_THRESHOLD=-7` in `.env`, then `docker compose up -d`); `rerank_score` in each
response's `sources` shows how close passages came. See [Reranking](#reranking).
```bash
# Reload the corpus
docker compose run --rm ingest

# Check which collection the rag_collection alias points to, and that it has vectors
curl http://localhost:6333/aliases
curl http://localhost:6333/collections/<collection name from above>
```

### Prometheus Not Scraping
```bash
# Restart Prometheus
docker compose restart prometheus

# Check targets
curl http://localhost:9090/api/v1/targets | jq
```

## 📈 Performance Benchmarks

With the mock LLM, which takes about 120 ms per answer, and 2 LLM workers. These were
measured before reranking was added; with it, throughput is the same (the LLM stage is
still the limit, see [Reranking](#reranking)).

| Setup | Clients | Throughput | p50 latency | p99 latency |
|---|---|---|---|---|
| Before concurrency and batching | 1 | 4.8 req/s | 210 ms | 215 ms |
| | 50 | 17 req/s | 2.9 s | 3.0 s |
| Defaults (`LLM_CONCURRENCY=4`) | 1 | 7.1 req/s | 144 ms | 156 ms |
| | 50 | 69 req/s | 716 ms | 805 ms |
| `LLM_CONCURRENCY=16` | 50 | 275 req/s | 180 ms | 234 ms |
| | 200 | 275 req/s | 715 ms | 769 ms |
| | 500 | 278 req/s | 1.5 s | 7.7 s |

Adding LLM workers scales throughput linearly (defaults, 100 clients):

| LLM workers | Throughput | p50 latency | p99 latency |
|---|---|---|---|
| 2 | 68 req/s | 1.4 s | 1.5 s |
| 4 | 139 req/s | 713 ms | 758 ms |

No request failed in any of these runs. Past saturation, extra clients wait in the queues
instead of failing. At 275 req/s the LLM stage is the limit: the encoder (batches of
about 7 queries, 23 ms each) and the retriever (5 ms per job) have room to spare.

Streaming (defaults, 2 LLM workers):

| Mock LLM | Clients | Endpoint | Throughput | First piece p50 | Whole answer p50 |
|---|---|---|---|---|---|
| About 120 ms per answer | 1 | `/query` | 7.0 req/s | | 145 ms |
| | 1 | `/query/stream` | 6.2 req/s | 30 ms | 164 ms |
| | 100 | `/query` | 69 req/s | | 1.4 s |
| | 100 | `/query/stream` | 57 req/s | 1.6 s | 1.7 s |
| 50 ms per word (like a slow LLM) | 1 | `/query/stream` | 0.5 req/s | 83 ms | 2.1 s |

With one client, text appears in 30 ms; with a slow LLM, after 83 ms instead of 2.1 s.
Under full load the first piece comes late too, because queries wait in the LLM queue
first. Streaming costs a little throughput with the fast mock: each of an answer's ~40
pieces is sent through Redis separately, which keeps an LLM thread busy about 25 ms longer
per answer. With a real LLM, whose answers take seconds, that is negligible.

*Measured with `utils/load_tester.py` (4 processes from 200 clients up; 2 for the
streaming runs), 15 to 20 s per run, on
one 16-core machine running the stack in rootless Podman. Treat the numbers as relative:
your hardware and LLM will differ.*

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **Qdrant** - Vector database
- **Redis** - Message queue
- **Prometheus** - Monitoring
- **Locust** - Load testing
- **FastAPI** - Web framework

## 📞 Contact

**Project Repository:** [Elastic-Rag](https://github.com/Seaweed-Boi/Elastic-Rag)

---

**Built for high-performance RAG systems**