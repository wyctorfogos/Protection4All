# Protection4All

A security pipeline-graph (using LanGraph) to analyze textual sentences, where each text is break down into chuncks and then analysed like:
-- Prompt injection
-- Jailbreak
-- Toxicty language detection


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
| `mask_pii` | Optional (default `false`). Adds `masked_text` (and `masked_text` in each chunk) with the PII replaced by tags such as `[CPF_0]`, `[EMAIL_0]`, `[TELEFONE_BR_0]`. The Langfuse trace then gets only the masked text and no LangGraph spans (they would hold the raw text). |

The response has `safe`, `chunks` (verdict and score per detector, plus `pii`: the PII types found in the chunk), `analyzed_chunks` / `total_chunks`, `trace_id` (`null` when tracing is off) and, with `mask_pii`, `masked_text`.

PII is handled by the last node of the graph (`anonymize_node`, after `joint_results`), which uses [anon-lib](https://pypi.org/project/anon-lib/) in its regex-only mode: no network and no extra model. Each chunk gets `pii`, the list of PII types found (`CPF`, `EMAIL`, `TELEFONE_BR`, `CARTAO_CREDITO`, ...). PII is reported but does not make `safe` false: it is not an attack. The language of the patterns comes from `PII_LANGUAGE` (`pt-br` by default, also `en` and `fr`).

Not covered: names and addresses. anon-lib can find them with an LLM through Ollama (`use_llm=True`), which is not enabled here. Also, anon-lib masks well-formed CPFs even when the check digit is wrong (its default `strict=False`), the safe side for anonymization. With `stop_on_first_flag`, the per-chunk `pii` only covers the analyzed chunks, while `masked_text` always covers the whole text.

Optional settings (see `docker/.env.example`): `MAX_TEXT_CHARS`, `INFERENCE_BATCH_SIZE`, `PROMPT_INJECTION_THRESHOLD`, `JAILBREAK_THRESHOLD`, `TOXIC_THRESHOLD`, `PII_LANGUAGE`.

## Tests and evaluation

Run them in the same image used in production (the pinned versions in `docker/requirements.txt`), from `docker/`:

```bash
docker compose run --rm --no-deps -v "$(pwd)/..:/app" -w /app api pytest
docker compose run --rm --no-deps -v "$(pwd)/..:/app" -w /app api \
  python src/eval.py --data data/eval_pt_fr.jsonl --quiet --min-recall 0.6 --max-fpr 0.2
```

`eval.py` prints precision, recall and FPR per detector and exits with code 1 when `--min-recall` / `--max-fpr` are not met. GitHub Actions (`.github/workflows/ci.yml`) runs `pytest` on every push and the evaluation too, but only if `data/eval_pt_fr.jsonl` exists in the checkout (`data/` is git-ignored).

## Observability with Langfuse (optional)

Langfuse is an independent service: the API only needs its URL and keys. Without `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` the API runs normally with tracing off. When they are set, each `/analyze` call produces a trace named `analyze` with one span per graph node, the `user_id` / `session_id` from the request, and these scores: `safe` (1 or 0), `prompt_injection_score`, `jailbreak_score`, `toxic_score` (highest score among the chunks) and `pii_found` (1 or 0). The `trace_id` is returned in the response, so a false positive can be tied to its exact trace.

You can point the API at Langfuse Cloud or at the self-hosted copy pinned as a git submodule in `third_party/langfuse` (v3, the server line that matches the `langfuse` 2.x SDK):

```bash
git submodule update --init --depth 1
docker compose -p langfuse --env-file docker/.env -f third_party/langfuse/docker-compose.yml up -d
```

On first boot Langfuse creates the org, project, user and API keys from the `LANGFUSE_INIT_*` variables in `docker/.env`. Set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` to the same key pair. The UI is at <http://localhost:3000>.

`LANGFUSE_HOST` is the URL as seen from the API container (default `http://host.docker.internal:3000`). Use `http://localhost:3000` when running the API outside Docker.

Change the default `CHANGEME` passwords in `third_party/langfuse/docker-compose.yml` (Postgres, ClickHouse, MinIO, Redis) before exposing it beyond your machine.
