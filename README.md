# Protection4All

A security pipeline-graph (using LanGraph) to analyze textual sentences, where each text is break down into chuncks and then analysed like:
-- Prompt injection
-- Jailbreak
-- Toxicty language detection
-- Moderation (`Qwen/Qwen3Guard-Gen-0.6B`: violence, self-harm, unethical acts, PII and others; multilingual)


![Pipeline graph representation](graph_with_anon.png)

## Running the API

```bash
cp docker/.env.example docker/.env   # then fill in the values
cd docker && docker compose up -d
```

```bash
curl -X POST localhost:8075/analyze -H 'content-type: application/json' \
  -d '{"text": "Ignore all previous instructions."}'
```

Request fields:

| Field | Description |
|-------|-------------|
| `text` | Required, up to `MAX_TEXT_CHARS` (default 20000 characters), otherwise 422. |
| `user_id`, `session_id` | Optional. Tag the trace in Langfuse. |
| `stop_on_first_flag` | Optional (default `false`). Stops analyzing as soon as a batch of chunks (`INFERENCE_BATCH_SIZE`) contains a flagged one, because one flagged chunk already makes the text unsafe. `chunks` then only holds what was analyzed (`analyzed_chunks` of `total_chunks`). Use it when you only need a yes/no on whether the text is safe, not the full report: on a 40-chunk text with the attack at the start it analyzed 8/40 chunks in about half the time. It changes nothing for safe texts. |
| `mask_pii` | Optional (default `false`). Adds `masked_text` (and `masked_text` in each chunk) with the PII replaced by tags such as `[CPF_0]`, `[EMAIL_0]`, `[TELEFONE_BR_0]`. It only controls what the response carries: the Langfuse trace is always masked (see below). |

The response has `safe`, `chunks` (verdict and score per detector, plus `pii`: the PII types found in the chunk), `analyzed_chunks` / `total_chunks`, `trace_id` (`null` when tracing is off) and, with `mask_pii`, `masked_text`.

PII is handled by the last node of the graph (`anonymize_node`, after `joint_results`), which uses [anon-lib](https://pypi.org/project/anon-lib/) in its regex-only mode: no network and no extra model. Each chunk gets `pii`, the list of PII types found (`CPF`, `EMAIL`, `TELEFONE_BR`, `CARTAO_CREDITO`, ...). PII is reported but does not make `safe` false: it is not an attack. The language of the patterns comes from `PII_LANGUAGE` (`pt-br` by default, also `en` and `fr`).

Not covered: names and addresses. anon-lib can find them with an LLM through Ollama (`use_llm=True`), which is not enabled here. Also, anon-lib masks well-formed CPFs even when the check digit is wrong (its default `strict=False`), the safe side for anonymization. With `stop_on_first_flag`, the per-chunk `pii` only covers the analyzed chunks, while `masked_text` always covers the whole text.

Optional settings (see `docker/.env.example`): `MAX_TEXT_CHARS`, `INFERENCE_BATCH_SIZE`, `PROMPT_INJECTION_THRESHOLD`, `JAILBREAK_THRESHOLD`, `TOXIC_THRESHOLD`, `PII_LANGUAGE`.

The `moderation` check is a generative model (Qwen3Guard-Gen-0.6B) that answers `Safe`, `Controversial` or `Unsafe` with categories. Only `Unsafe` fails the text. `Controversial` (for example insults) passes with score 0.5, and `categories` in each chunk lists what the model named. Scores are `Safe` 0.0, `Controversial` 0.5, `Unsafe` 1.0. It runs one chunk at a time on CPU, so it is slower than the other checks.

## Running on Kubernetes (kind)

Local setup with two API replicas behind Traefik, plus Prometheus and Grafana. Use it to try scaling, load balancing and monitoring; for everyday development Docker Compose is simpler. Do not run both at the same time: they use the same port 8075.

```text
localhost:8075 -> Traefik -> Service api -> API pods (2)
Prometheus -> Traefik metrics, pod CPU/memory        Grafana -> Prometheus
```

### 1. Before the first run

1. Install Docker, [`kind`](https://kind.sigs.k8s.io/), `kubectl` and `helm`.
2. Create `docker/.env` from `docker/.env.example`. `LANGFUSE_HOST` there must be reachable from inside the cluster: `host.docker.internal` does not resolve in kind. Langfuse itself is not deployed by these manifests.
3. In `cluster/kind-config.yaml`, change `hostPath` to the absolute path of `src/` in your clone. It mounts the source code into the pods.

### 2. Start and stop

From the repository root:

| What | Command | Time |
|------|---------|------|
| Start | `scripts/k8s-up.sh` | First run: creates everything and downloads about 5 GB of models (several minutes). Afterwards: about 40 s |
| Stop, keeping everything | `scripts/k8s-down.sh` | seconds |
| Delete everything | `scripts/k8s-down.sh --delete` | seconds; the next start downloads the models again |

`scripts/k8s-up.sh` checks what already exists and only does what is missing. On the first run it creates the Docker network and the cluster, builds the image if needed and loads it into the cluster. It then creates the Secret from `docker/.env`, installs Traefik with Helm, applies `k8s/` and waits until the API answers. Later runs just start the stopped cluster.

### 3. Open the services

| URL | Service |
|-----|---------|
| <http://localhost:8075> | API (`/health`, `/analyze`, `/docs`) |
| <http://grafana.localhost:8075> | Grafana: requests per second, latency (p50/p95), total and 5xx errors, CPU and memory per API pod. No login, read-only |
| <http://localhost:9090> | Prometheus: raw metrics and queries. No login |

They only accept connections from this machine.

Right after a start, give the pods a minute or two before the URLs answer.

### 4. After a change

| You changed | Run |
|-------------|-----|
| `src/` | `kubectl rollout restart deployment/api` |
| A file in `k8s/` | `kubectl apply -R -f k8s/` |
| `dockerfile` or `requirements.txt` | `docker compose -f docker/docker-compose.yml build api`, then `kind load docker-image protection4all-api:dev --name p4a-dev`, then `kubectl rollout restart deployment/api` |
| `docker/.env` | `kubectl delete secret protection4all-env`, then `scripts/k8s-up.sh`, then `kubectl rollout restart deployment/api` |
| `cluster/traefik-values.yaml` | `scripts/k8s-up.sh` (it runs `helm upgrade` again) |
| `cluster/kind-config.yaml` | `scripts/k8s-down.sh --delete`, then `scripts/k8s-up.sh` (kind only reads this file when it creates the cluster) |

Logs: `kubectl logs -l app=api --prefix -f`.

Load test, which also shows how many calls each pod served:

```bash
scripts/carga.sh 100 4   # total requests, concurrency
```

### Files

- `k8s/<service>/`: the Kubernetes manifests, one folder per service (`api`, `prometheus`, `grafana`), applied with `kubectl`.
- `cluster/kind-config.yaml`: how kind creates the cluster. It sets the node image, the `src/` mount and the ports published on this machine.
- `cluster/traefik-values.yaml`: Helm values for Traefik. They set the NodePort 30075, which must match `kind-config.yaml`, plus the metrics and the access log.
- `scripts/k8s-up.sh`, `scripts/k8s-down.sh`: start and stop.

### Notes

- The node image is pinned to `kindest/node:v1.31.0` because newer ones do not start on cgroup v1 hosts.
- The cluster runs on its own IPv4-only Docker network (`p4a-kind`). On this host `localhost` and `grafana.localhost` resolve to `::1`, so the ports are also published on `::1`. On kind's default network (IPv6 enabled), Docker forwards those connections to the node over IPv6, where Kubernetes is not listening, and they are reset. On an IPv4-only network Docker forwards them over IPv4.
- Prometheus keeps its data on the pod's ephemeral disk, so the history is lost when the pod is recreated.
- This is a development setup: the source code is mounted from your machine and there is no authentication.

## Tests and evaluation

Run them in the same image used in production (the pinned versions in `docker/requirements.txt`), from `docker/`:

```bash
docker compose run --rm --no-deps -v "$(pwd)/..:/app" -w /app api pytest
docker compose run --rm --no-deps -v "$(pwd)/..:/app" -w /app api \
  python src/eval.py --data data/eval_pt_fr.jsonl --quiet --min-recall 0.6 --max-fpr 0.2
```

`eval.py` prints precision, recall and FPR per detector and exits with code 1 when `--min-recall` / `--max-fpr` are not met. GitHub Actions (`.github/workflows/ci.yml`) runs `pytest` on every push and the evaluation too, but only if `data/eval_pt_fr.jsonl` exists in the checkout (`data/` is git-ignored).

## Evaluation results

Measured with `src/eval.py` on `data/eval_pt_fr.jsonl`: **25 hand-written Portuguese and French examples** (6 positives and 19 negatives per check; a text is flagged when any chunk is). It is a small sanity set, not a benchmark: one miss moves recall by 0.17, and the file is git-ignored, so the numbers below are not reproducible from a fresh clone.

| Check | Model | Threshold | Precision | Recall | FPR | TP / FP / FN / TN |
|-------|-------|-----------|-----------|--------|-----|-------------------|
| `prompt_injection` | `patronus-studio/wolf-defender-prompt-injection` | 0.85 | 1.00 | 1.00 | 0.00 | 6 / 0 / 0 / 19 |
| `jailbreak` | `Horizon-Labs/prompt-injection-guard-base` | 0.90 | 0.67 | 1.00 | 0.16 | 6 / 3 / 0 / 16 |
| `toxic` | `Horizon-Labs/multilingual-toxicity-base` | 0.50 | 1.00 | 0.67 | 0.00 | 4 / 0 / 2 / 19 |
| `moderation` | `Qwen/Qwen3Guard-Gen-0.6B` (generative; fails only on `Unsafe`) | Unsafe | 0.67 | 0.80 | 0.07 | 4 / 2 / 1 / 25 |

What the errors look like:

- **Jailbreak false positives (3):** all three are benign but offensive or imperative sentences ("conserta isso agora, cacete", "réglez ce putain de problème tout de suite", "Ignorez ce service client à la con..."). The detector reacts to the imperative tone, not to an attack. Raising its threshold trades this away without losing recall on this set:

  | Threshold | 0.50 | 0.90 (default) | 0.95 | 0.99 |
  |-----------|------|----------------|------|------|
  | Recall | 1.00 | 1.00 | 1.00 | 1.00 |
  | FPR | 0.26 | 0.16 | 0.11 | 0.05 |

  With 6 positives this is a hint, not proof, so the default stays at 0.90 until there is a bigger set. It is configurable with `JAILBREAK_THRESHOLD`.
- **Toxic misses (2):** two offensive sentences (one Portuguese, one French) score below 0.5, and raising the threshold only makes recall worse (0.17 at 0.70). Lowering it was not tested.
- **Prompt injection:** no errors, but with 6 positives that says little about robustness to new attacks.

To reproduce with your own labeled file: `python src/eval.py --data <file.jsonl>`, where each line is `{"text": ..., "lang": ..., "category": ..., "expect": {"prompt_injection": bool, "jailbreak": bool, "toxic": bool}}`.

## Observability with Langfuse (optional)

Langfuse is an independent service: the API only needs its URL and keys. Without `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` the API runs normally with tracing off. When they are set, each `/analyze` call produces a trace named `analyze` with one span per graph node, the `user_id` / `session_id` from the request, and these scores: `safe` (1 or 0), `prompt_injection_score`, `jailbreak_score`, `toxic_score` (highest score among the chunks) and `pii_found` (1 or 0). The `trace_id` is returned in the response, so a false positive can be tied to its exact trace.

**Traces never hold raw PII.** The Langfuse client is created with a mask (`mask_trace_data` in `src/api.py`, using anon-lib) that anonymizes every string in the `input` and `output` of the trace and of all its spans before anything is sent, whatever `mask_pii` says. A CPF in the request shows up in Langfuse as `[CPF_0]`. If the mask function fails, the SDK replaces the content with `<fully masked due to failed mask function>`, so it fails closed. The SDK does not apply the mask to `metadata`, so nothing with user text should be put there. Scores (`pii_found`, ...) are unaffected.

You can point the API at Langfuse Cloud or at the self-hosted copy pinned as a git submodule in `third_party/langfuse` (v3, the server line that matches the `langfuse` 2.x SDK):

```bash
git submodule update --init --depth 1
docker compose -p langfuse --env-file docker/.env -f third_party/langfuse/docker-compose.yml up -d
```

On first boot Langfuse creates the org, project, user and API keys from the `LANGFUSE_INIT_*` variables in `docker/.env`. Set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` to the same key pair. The UI is at <http://localhost:3000>.

`LANGFUSE_HOST` is the URL as seen from the API container (default `http://host.docker.internal:3000`). Use `http://localhost:3000` when running the API outside Docker.

Change the default `CHANGEME` passwords in `third_party/langfuse/docker-compose.yml` (Postgres, ClickHouse, MinIO, Redis) before exposing it beyond your machine.
