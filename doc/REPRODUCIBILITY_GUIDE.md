# Reproducibility guide

Use this guide to verify the published results, exercise all five methods offline, or run a fresh comparison on the included Orchard Relay corpus. Commands use Bash from the repository root, where `uv.lock` and `compose.yaml` are located. The verified software environment is Linux x86-64, Python 3.13.11 and uv 0.9.26.

Read [Which benchmark should I use?](BENCHMARKS.md) before choosing a workflow. Station Returns supplied the research results. Its corpus-only package is separate from this repository. All live benchmark commands below use Orchard Relay.

| Workflow | Inputs | What it establishes |
| --- | --- | --- |
| Published aggregate verification | Shipped aggregate JSON and supplementary table inputs | Checks schedule and count identities and renders tables and SVGs from stored summaries. |
| Deterministic offline verification | Newly authored fixtures and provider/storage doubles | Exercises the five implementation paths with predictable answers, provenance checks and no provider or database calls. |
| Fresh public live benchmark | Orchard Relay reports, questions, reference annotations, PostgreSQL and eligible OpenAI API access | Runs the same five retrieval implementations under a common reader on a new, small synthetic workload. Local model answers, usage and latency may vary. |
| Fresh Station Returns replication | Original corpus, 24 questions, gold evidence, research settings, runner, scoring tools and new reviews | Unavailable here. The corpus alone would support rebuilding indexes. The held-out evaluation materials remain in custody. |
| Historical end-to-end reconstruction | Original corpora, held-out questions, references, captured rankings and responses, usage traces, judgments and historical software and settings | Requires evaluator-controlled records. New model calls cannot recover the original execution. |

If you have the separate Station Returns archive, verify its external digest before extraction. Follow its README to check the 247 embedded digests and both manifests. Index each layout separately to avoid duplicating the 64 shared reports.

## Install the environment

Extract the lab ZIP and enter the directory containing `uv.lock`. If you have the accompanying `archive.sha256`, run `sha256sum --strict --check archive.sha256` beside the original ZIP before extraction. GitHub’s [Code → Download ZIP](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-files-from-github) creates a different archive. Check the extracted files with `SHA256SUMS` in either case.

To clone instead, copy the HTTPS clone URL from the GitHub **Code** menu and substitute it below.

```bash
git clone '<HTTPS clone URL copied from GitHub>' rag-comparison-lab
cd rag-comparison-lab
```

Install uv 0.9.26 with pipx or use the [official release](https://github.com/astral-sh/uv/releases/tag/0.9.26). If uv is already installed, start with `uv --version`. Python provisioning and dependency installation may download software. They invoke no inference. [uv installation](https://docs.astral.sh/uv/getting-started/installation/) · [uv-managed Python](https://docs.astral.sh/uv/guides/install-python/)

```bash
pipx install 'uv==0.9.26'
uv --version
uv python install 3.13.11
uv sync --locked --python 3.13.11 --group dev
uv run --offline --no-sync python --version
uv run --offline --no-sync rag-lab --help
```

## Verify and render offline

These commands need no API key, PostgreSQL, tokenizer downloads or external plotting package after installation. The fixtures use their own local tokenizer double. The offline guard denies network connections and subprocess launches inside each check.

```bash
uv run --offline --no-sync python -B offline_guard.py demo
uv run --offline --no-sync python -B offline_guard.py test
uv run --offline --no-sync python -B offline_guard.py aggregate
sha256sum --strict --check --quiet SHA256SUMS

uv run --offline --no-sync python -B -m benchmark.render published \
  --output results/reproduced-publication
```

Expect ten scripted outcomes with zero provider calls, 68 passing tests and a successful aggregate check. The checksum command is silent on success. Use a fresh output directory for each render.

The renderer produces eight tables in `tables.md` and four comparative SVGs from the [aggregate results](../publication-aggregates.json) and [supplementary inputs](../benchmark/published_table_inputs.json). It uses a portable layout and reads the published intervals and adjusted p-values directly. The architecture diagram is static. [Compare the first table with the README](#check-the-published-results).

## Inspect the public benchmark

The newly authored corpus contains five Orchard Relay reports in the [small manifest](../benchmark/data/small/manifest.json) and nine in the [large manifest](../benchmark/data/large/manifest.json). The large corpus retains the same five source files and adds four distractors. Six [public questions](../benchmark/questions.json) span exact quantities, entity scope, a dependent join, a corrected notice, and two unanswerable cases. The [reference file](../benchmark/references.json) specifies components, original-source quotes and why a question is unanswerable. Only original reports are indexed. The launcher records the expected reference digest without reading the annotations. The scorer verifies that digest before using them.

The [benchmark configuration](../benchmark/config.json) binds both manifests and the question and reference files by SHA-256, and fixes the model profile and limits. The offline plan verifies corpus bytes and shows all scheduled cases and resource ceilings. Treat this panel as a public demonstration with visible references. Avoid adapting retrieval or prompts to these cases and then presenting the same observations as a held-out result. The historical comparison used 64 and 176 reports and a separate 24-question held-out panel. Its AI-adjudicated judgments remain in evaluator custody. [Historical methodology](METHODOLOGY.md)

```bash
uv run --offline --no-sync python -B -m benchmark.run plan
uv run --offline --no-sync python -B -m benchmark.run plan --size small --case P03
```

## Prepare local storage and model access

Install Docker Engine with the Compose plugin or Docker Desktop for the live workflow. The lab connects to PostgreSQL 16 at `127.0.0.1:55432` with database `rag_lab` and user `raglab`. The [Compose file](../compose.yaml) pins an image with pgvector. Use a dedicated Compose project and an unused port 55432. If another application occupies the port, stop and choose a separate lab environment. Starting Compose may download the database image and allocate a persistent volume. No inference occurs. [Docker installation](https://docs.docker.com/get-started/get-docker/) · [Compose startup and health checks](https://docs.docker.com/reference/cli/docker/compose/up/)

### Set the database password

The template leaves `POSTGRES_PASSWORD=` empty. Compose requires a value before it can start `db`. If you already initialized a database volume, reuse its original password in `.env` and skip to [Start and verify PostgreSQL](#start-and-verify-postgresql). Changing `.env` does not change the password stored in PostgreSQL.

An exported `POSTGRES_PASSWORD` takes precedence over `.env` in Compose. If it is empty or stale, run `unset POSTGRES_PASSWORD` before continuing.

For a **new database**, run this block even if you already copied `.env.example`. If neither the shell nor the file supplies a password, it saves a random one in `.env` without displaying it. It preserves other settings.

```bash
docker compose version
if [ ! -e .env ]; then (umask 077; cat .env.example > .env); fi
chmod 600 .env
uv run --offline --no-sync python -B - <<'PY'
import os
import secrets
from dotenv import dotenv_values, set_key

password = os.getenv("POSTGRES_PASSWORD") or dotenv_values(".env").get("POSTGRES_PASSWORD")
if not password:
    set_key(".env", "POSTGRES_PASSWORD", secrets.token_hex(32), quote_mode="never")
PY
```

Leave `OPENAI_API_KEY` blank until you intend to use the provider. Keep `.env`, tokenizer cache and generated traces local.

### Start and verify PostgreSQL

Run the commands together. The `&&` operators stop the sequence at the first failure so you can fix it before retrying.

```bash
docker compose -p orchard-rag-benchmark config --quiet &&
docker compose -p orchard-rag-benchmark up --wait --wait-timeout 90 db &&
uv run --offline --no-sync rag-lab init-db &&
docker compose -p orchard-rag-benchmark exec -T db psql -X -v ON_ERROR_STOP=1 \
  -U raglab -d rag_lab -c 'SHOW server_version' \
  -c "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
```

Successful `init-db` verifies the application's password-authenticated connection over the published port, checks PostgreSQL major version and initializes the lab schema. The two SQL commands show the server and installed extension versions. `docker compose -p orchard-rag-benchmark stop db` stops the service and keeps its volume.

### Configure model access

Before any live model operation, create an [OpenAI project API key](https://platform.openai.com/api-keys) with the necessary permissions and set `OPENAI_API_KEY` privately. The plan prints the configured model IDs. The profile uses `gpt-6-luna` for reading, enrichment and Graph language operations, `gpt-6.1-terra` for agent assessment and `text-embedding-3-small` for embeddings. The provider paths also require the Responses input-token count endpoint and the usage categories and model IDs checked by the lab. Endpoint or project access can change.

The optional check below contacts OpenAI for model metadata without generating or embedding any content. It confirms that the project can inspect the three IDs. Model metadata alone cannot verify endpoint behavior, billing terms or the service tier. [OpenAI model retrieval](https://developers.openai.com/api/reference/resources/models/methods/retrieve)

```bash
uv run --offline --no-sync python -B - <<'PY'
import os
from dotenv import dotenv_values
from openai import APIError, OpenAI
from rag_lab.provider import BASE_URL

key = os.environ.get("OPENAI_API_KEY") or dotenv_values(".env").get("OPENAI_API_KEY")
if not key:
    raise SystemExit("Set OPENAI_API_KEY privately before querying model metadata")
with OpenAI(api_key=key, base_url=BASE_URL, max_retries=0, timeout=15) as client:
    for model in ("text-embedding-3-small", "gpt-6-luna", "gpt-6.1-terra"):
        try:
            print(client.models.retrieve(model).id)
        except APIError as error:
            raise SystemExit(f"{model}: {type(error).__name__}") from None
PY
```

In `uv run --offline --no-sync`, `--offline` controls uv's dependency resolution. Live lab commands and the optional model check still contact their configured services. Live embedding, enrichment, graph and reader requests can send question and document text to OpenAI. The public fixture and aggregate commands use the offline guard.

## Prepare documents and build indexes

The application expects exact `cl100k_base` and `o200k_base` tokenizer files in a local cache for real corpus parsing. Provision the two public vocabularies once. This contacts the tokenizer file host and consumes no inference. The pinned tiktoken package verifies the downloads and the lab rechecks the cache hashes before loading them. Keep the repository-local cache out of commits. Export the same setting in each terminal used for local builds or queries.

```bash
export TIKTOKEN_CACHE_DIR="$PWD/.tokenizer-cache"
uv run --offline --no-sync python -B - <<'PY'
import tiktoken
from rag_lab.tokenizers import cached_encoding

for name in ("cl100k_base", "o200k_base"):
    tiktoken.get_encoding(name)
    print(name, cached_encoding(name)[1])
PY
```

Check the two manifests using the plan before computing CLI arguments. The following shell helper reads the expected digest from the public config. Use the same manifest, default 500-token windows with 64-token overlap, and the same profile for builds and queries. `build --dry-run` parses, chunks and estimates locally with neither PostgreSQL nor provider access.

```bash
set -e
profile=expanded-mixed-v1
corpus_args() {
  manifest="benchmark/data/$1/manifest.json"
  manifest_sha="$(uv run --offline --no-sync python -B -c \
    'import json,sys; print(json.load(open("benchmark/config.json"))["corpora"][sys.argv[1]]["sha256"])' "$1")"
}
for size in small large; do
  corpus_args "$size"
  for method in vector contextual graph; do
    uv run --offline --no-sync rag-lab build --method "$method" --dry-run \
      --manifest "$manifest" --manifest-sha256 "$manifest_sha" --model-profile "$profile"
  done
done
```

These dry runs describe five and nine original passages, one per short report, for the two sizes. Vector construction uses one embedding per new passage. Contextual cold construction uses an input count, enrichment generation and embedding per passage, with cache reuse where available. Graph extraction, summarisation and vector work depend on the actual entities and relations returned. Graph's dry run gives source workload and the index fingerprint. Its request estimate is intentionally unknown.

`ingest` stores parsed originals in PostgreSQL without provider calls. The build commands below **enable paid provider work**. They use per-index reservation caps. Review the proposed resource envelope and your provider terms before executing them.

```bash
for size in small large; do
  corpus_args "$size"
  uv run --offline --no-sync rag-lab ingest \
    --manifest "$manifest" --manifest-sha256 "$manifest_sha"
  for method in vector contextual graph; do
    case "$method" in
      vector) requests=12; tokens=8000; seconds=180 ;;
      contextual) requests=36; tokens=60000; seconds=300 ;;
      graph) requests=400; tokens=200000; seconds=600 ;;
    esac
    uv run --offline --no-sync rag-lab build --method "$method" --allow-api \
      --manifest "$manifest" --manifest-sha256 "$manifest_sha" --model-profile "$profile" \
      --max-requests "$requests" --max-tokens "$tokens" --max-seconds "$seconds"
  done
done
```

| Build per corpus | Request cap | Token cap | Active seconds | Conservative modeled USD at the bundled rate card |
| --- | ---: | ---: | ---: | ---: |
| Original dense | 12 | 8,000 | 180 | 0.00016 |
| Contextual | 36 | 60,000 | 300 | 0.03000 |
| GraphRAG | 400 | 200,000 | 600 | 0.10000 |
| Both corpus sizes combined | 896 | 536,000 | 2,160 | 0.26032 |

Hybrid builds its BM25 scorer in memory per query. Hybrid and Agentic Hybrid reuse the compatible dense index. Agentic Hybrid's assessment can schedule one distinct follow-up Hybrid search. Contextual uses a separately fingerprinted index, and GraphRAG uses separate PostgreSQL workspaces plus local readiness files under `results/graph-indexes/`. Keep the database volume and its local graph files together. The supported build command can report `reused` for a compatible completed index. Reused storage saves provider work. Changing the corpus, chunk layout or graph/enrichment profile may require a new index. Evidence budget changes affect queries only.

Successful dense and contextual builds retain 14 vectors total across the two sizes for each index type, giving 86,016 bytes of nominal float32 vector payload per type. Native graph entity and relation storage, table overhead, source text and the Compose image are additional. The local machine needs Docker storage and CPU for PostgreSQL, parsing and ranking. Model inference runs at the provider, so the workflow requires no local GPU. The observed historical costs and latencies come from different corpus sizes and should not be used as a live estimate for this panel.

## Run the comparison

**Choose one paid run below.** The examples overlap. Running all three charges for the preliminary queries again in the full comparison. To change methods, specify `vector`, `hybrid`, `contextual`, `graph` or `agentic` in both `plan` and `run`. Use the matching `query_envelope` limits and a new output directory.

```bash
uv run --offline --no-sync python -B -m benchmark.run plan \
  --size small --case P03 --method vector
```

**One Vector query** on the small corpus

```bash
uv run --offline --no-sync python -B -m benchmark.run run \
  --size small --case P03 --method vector --output results/orchard-one-vector \
  --allow-api --max-requests 3 --max-tokens 9000 --max-modeled-usd 0.0045
```

**All five methods** for one question on the small corpus

```bash
uv run --offline --no-sync python -B -m benchmark.run run \
  --size small --case P03 --output results/orchard-one-case \
  --allow-api --max-requests 31 --max-tokens 61000 --max-modeled-usd 0.1115
```

**Full comparison** across 60 positions

```bash
uv run --offline --no-sync python -B -m benchmark.run run \
  --output results/orchard-comparison --allow-api \
  --max-requests 372 --max-tokens 732000 --max-modeled-usd 1.338
```

The launcher calls `rag-lab ask` with the versioned manifest and the shared query settings. It rotates method starts and alternates the starting corpus size across questions. Every scheduled position is written to `plan.json` before execution. Per-position artifacts include the CLI output, citations, the native JSONL trace with candidate coordinates, delivered IDs, latency and token usage, and an explicit disposition. A mechanical rejection stays in the schedule. An operational error stops the launcher and leaves later positions unstarted. The launcher correlates new native logs to the exact slot even if the child stops before reporting its path. A truncated final JSONL record does not erase completed provider events. An ambiguous trace is left unresolved. Run campaigns sequentially against the dedicated lab directory. The command never resumes in an existing output directory. The native index and query logs also remain in the application `results/` directory.

The default budget is five passages and 3,000 serialized evidence tokens. Add `--passages 10 --evidence-tokens 6000` to both the plan and a fresh run to compare another reading budget. This example launcher reruns retrieval at each budget. The historical development reader-budget trial reused one ranking per block. Combined effects from fresh retrieval, generation and cache history can differ from that matched design.

Vector, Hybrid and Contextual queries reserve up to three provider attempts each. Agentic Hybrid reserves six and GraphRAG sixteen. Input-count requests use the same allowance. The launcher does not retry requests automatically. Native provider attempt timeout is 30 seconds. Each query has a 150-second active limit plus a separate bounded launcher wait for process cleanup.

The 60-position ceiling budgets each slot separately and rejects a campaign whose full reservation exceeds your specified limits. Modeled USD uses the worst eligible per-token rate for each slot under the [bundled historical Standard rate card](../src/rag_lab/pricing.py). The combined reservation for the six builds and full run is 1,268 requests, 1,268,000 tokens and USD 1.59832 at that rate card. Optional preliminary queries are separate campaigns. Actual usage may be much lower. These are conditional modeled limits. A different provider rate, tier, accounting mismatch or unreported attempt can affect actual charges. Check project terms and billing separately. The lab stops on reported configuration or accounting mismatches and retains partial records. Report known priced usage and flag any unresolved spend.

## Generate the comparison

From the repository root, use the run directory containing `plan.json`. For a single query or case, substitute its directory for `results/orchard-comparison` throughout the remaining commands. A stopped campaign with a saved plan can also be inspected. **The default report works offline without a worksheet.** It ignores any existing `judgments.json`.

```bash
uv run --offline --no-sync python -B -m benchmark.score report \
  results/orchard-comparison --output results/orchard-comparison/report.json &&
uv run --offline --no-sync python -B -m benchmark.render live \
  --report results/orchard-comparison/report.json --output results/orchard-charts &&
cat results/orchard-charts/tables.md
```

Use a fresh report filename and chart directory. If the report already exists, you can run just the render command with a new chart directory. To reread an existing comparison, open the files below.

## Read the results

### Read your Orchard Relay results

The [evaluation metrics guide](EVALUATION_METRICS.md) explains the denominators and shows [why a correct answer can lack citation support](EVALUATION_METRICS.md#a-worked-example).

Start with `results/orchard-charts/answers.md` in a Markdown viewer. Each question shows the reference answer, responses by corpus size and method, and the numbered passages each answer cited. For example, on P03 check whether the answer links T-83 to FL-2 and FL-2 to Wren Shed. Read both passages to decide whether they support those links.

| File | What to check |
| --- | --- |
| `results/orchard-charts/tables.md` | Check the schedule and compare evidence, abstentions, timing and modeled query cost for each method and corpus size. |
| `results/orchard-charts/public-comparison.svg` | Open in a browser to compare evidence coverage, correct abstentions and latency across methods. |
| `results/orchard-comparison/report.json` | Inspect `all`, `by_method`, `by_size` and individual `positions`, including the original text of cited passages. |

**Check completion first.** The full run schedules 60 positions across five methods, two corpus sizes and six questions. A partial run is marked in the title. Check the status counts even when the schedule is complete. A valid response passed the mechanical checks. It can still contain factual errors.

**Read each row.** In the full comparison, each method answers four answerable questions and two unanswerable questions per corpus size.

| Column | How to interpret it |
| --- | --- |
| Rankings and Recall@5 | Check how many answerable rankings were observed, then read the mean fraction of required evidence groups found in the first five passages. |
| Full evidence | Among observed answerable rankings, how often the prepared context contained every required evidence group. A value of `4/4` means four complete contexts. A reader can still fail or answer incorrectly. |
| Correct abstention | How often the model explicitly abstained on unanswerable questions. A value of `2/2` means it abstained on both. |
| False abstention | How often the model explicitly abstained on answerable questions. Lower is better. |
| Median s and Modeled USD | Median end-to-end query time in seconds and total modeled query cost for that row. Build costs are separate. |

You can finish here. The default report labels answer quality as unreviewed. For numerical scores of grounded answers or citation support, continue to [Optional answer quality scoring](#optional-answer-quality-scoring).

### Check the published results

After [offline rendering](#verify-and-render-offline), print the first table and compare its **Pooled grounded** and **Correct abstention** columns with the [README](../README.md#what-the-comparison-found).

```bash
sed -n '1,11p' results/reproduced-publication/tables.md
```

For example, Hybrid should show 30/36 grounded answers and 6/12 correct abstentions. Check all five rows for exact agreement. Open `results/reproduced-publication/held-out.svg` for grounded answers by corpus size and paired differences. Matching counts confirm that the regenerated table agrees with the published summaries. Repeating the original 24-question evaluation requires separately held materials. The six-question Orchard Relay run uses a different corpus and has its own scores.

## Optional answer quality scoring

Skip this entire section if you only want to inspect the comparison. Use it to add human judgments of correctness, required components, relevance and citation support. The following commands write separate outputs, so you can keep the original comparison.

### 1. Create the worksheet once

Create `judgments.json` from this run’s captured answers and traces. If it already exists for this run, go to step 2. The scorer rejects judgments from a different capture even if the plan is identical.

```bash
uv run --offline --no-sync python -B -m benchmark.score review \
  results/orchard-comparison --output results/orchard-comparison/judgments.json
```

### 2. Record judgments for answer quality

Open `results/orchard-comparison/judgments.json` in an editor. Work through every entry in `reviews`. Compare the answer with the reference, the original passages in `top_five` and the context in `delivered`. Edit only `relevance`, `components` and `claims`. Each entry is bound to its captured answer and trace, so generate a new worksheet for each fresh run.

For example, suppose position `001` answers that Alder received 42 seed trays in spring and cites the spring register. After confirming the quantity in the cited passage, replace `"receiving": null` and the empty claims list with the following fields. **Replace the placeholder with the actual `passage_id` from that answer's `citations` list.** Keep the rest of the entry, including its reference and relevance map.

```json
{
  "components": {"receiving": true},
  "claims": [
    {
      "text": "Alder received 42 seed trays in spring.",
      "correct": true,
      "supporting_citations": ["<passage_id for the cited spring register>"]
    }
  ]
}
```

Use these rules for each entry, including answers that differ from the example.

- **Relevance.** For each top-five passage, enter `relevant` if the original directly answers the question or supplies a necessary link. Enter `irrelevant` if it does neither. Leave `unjudged` if you did not assess it. Precision divides by five, even with fewer retrieved passages. The lower bound credits relevant passages and the upper bound also credits unjudged passages.
- **Required components.** For a mechanically valid substantive response, mark each component `true` only if the answer supplies that component correctly. Use `false` for missing or wrong components. The scorer checks evidence-group recall against the first five passages and complete coverage separately in the full ranking and delivered context. A complete alternative may be covered by contiguous original intervals from the same source. A missing ranking has no observed relevance or coverage result and is separately counted.
- **Material claims.** For every valid substantive answer, even on an unanswerable question, add one object per material factual claim. For example, the assignment of T-83 to FL-2 and the landing of FL-2 at Wren Shed are separate claims. Assess each claim against the reference and originals. Include only cited, delivered passages that support that claim in `supporting_citations`. Use `[]` for an unsupported claim.
- **Abstention and validity.** Leave `claims` empty and `components` empty for explicit abstentions, invalid responses or other non-substantive positions. Correct abstention requires a valid explicit abstention on an unanswerable case. The primary score divides grounded successes by scheduled answerable positions. A grounded answer must be valid, correct, component-complete and cited at every material claim. Invalid, failed, interrupted and unstarted observations receive no success credit and their dispositions remain visible, so a partial campaign is interpretable.
- **Semantic review.** A human reviewer completes this worksheet using the provided annotations and original evidence. A second independent reviewer can adjudicate disagreement before calculation. The tool makes no AI judging calls. Any separately commissioned AI review would involve additional inference and a distinct disclosure, budget and custody decision.

### 3. Check, score and render

Save the worksheet and run this block together. `check` validates the worksheet against the run without writing files. If it says `Review pending`, finish the indicated entry and any remaining entries, then rerun this block. The `&&` operators stop the sequence before scoring an incomplete worksheet or rendering a missing report.

Use a fresh report filename and chart directory. If you change the report path, update both `--output` for scoring and `--report` for rendering.

```bash
uv run --offline --no-sync python -B -m benchmark.score check \
  results/orchard-comparison --judgments results/orchard-comparison/judgments.json &&
uv run --offline --no-sync python -B -m benchmark.score report \
  results/orchard-comparison --judgments results/orchard-comparison/judgments.json \
  --output results/orchard-comparison/reviewed-report.json &&
uv run --offline --no-sync python -B -m benchmark.render live \
  --report results/orchard-comparison/reviewed-report.json --output results/orchard-reviewed-charts
```

Open `results/orchard-reviewed-charts/tables.md` and `results/orchard-reviewed-charts/public-comparison.svg`. Grounded answers must be correct, complete and supported at every material claim. Citation precision is the fraction of claim–citation pairs that support the claim. Citation completeness is the fraction of material claims supported by at least one citation.

For a closer comparison, inspect `by_method` and `paired_grounded` in `results/orchard-comparison/reviewed-report.json`. Each paired result lists wins, ties and losses for the first method against the second. In a partial run, failed or unstarted positions can affect these counts. Cost per grounded answer includes unsuccessful answerable attempts. It is undefined when answerable spend is incomplete or there are no grounded successes.

## Optional build costs

The build command prints a `run_file` on completion and retains a native trace after expected failures. Use the path it prints to summarize index time and cost separately.

```bash
uv run --offline --no-sync python -B -m benchmark.score build-cost \
  'results/<build trace filename>.jsonl'
```

## Troubleshoot and interpret

| Symptom | Check |
| --- | --- |
| Missing wheel or wrong Python | Confirm `uv --version` and Python 3.13.11. Run the pinned sync while package downloads are available. |
| Tokenizer provisioning error | Re-export `TIKTOKEN_CACHE_DIR` and repeat the cache setup. Confirm both verified vocabularies load before running a real dry run. |
| `required variable POSTGRES_PASSWORD is missing a value` or `rag-lab: Set POSTGRES_PASSWORD` | [Set the database password](#set-the-database-password), then retry from `config --quiet`. If Compose failed before startup, `service "db" is not running` is a consequence of that failure. |
| Port, authentication or extension error | Check the Compose project health, verify the published port and `.env` against the dedicated volume, and run `rag-lab init-db`. The app requires PostgreSQL 16. |
| Corpus or receipt mismatch | Check the manifest SHA-256 and original source files. Use the same manifest, chunk layout and model profile for ingest, build and ask. |
| Partial GraphRAG directory or inventory mismatch | Preserve the failed trace and storage. Use a fresh isolated lab checkout and database/volume for a new attempt if you decide to retry. A partial graph directory is not a completed index. |
| Model, service tier or usage mismatch | Inspect local trace status and verify provider access and terms. Access to the recorded model IDs and exact meter fields is a live prerequisite. |
| `Finish required-component judgments at 001` or `Review pending` | For immediate comparison, [run the report without `--judgments`](#generate-the-comparison). Only [optional answer quality scoring](#optional-answer-quality-scoring) requires a completed worksheet. |
| Missing `report.json` | Check the first command in [Generate the comparison](#generate-the-comparison). If an earlier render left an empty chart directory, choose a fresh directory for `--output`. |
| Partial benchmark or missing scores | Review the first operational failure and the native logs. Keep every scheduled position and label any subsequent new campaign separately. |

Fixed inputs and settings help compare fresh Orchard Relay runs. Provider model changes and stochastic generation can change ranking or answers. API availability, request order and cache history change measured costs and timings. These conditions also limit what can be inferred from the [historical results](RESULTS_AND_FINDINGS.md). Public aggregate verification, fixture behavior and fresh replication each answer a different reproducibility question.
