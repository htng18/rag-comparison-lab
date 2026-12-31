# Research methodology

The comparison asks whether retrieval design changes grounded answers and abstention, where failures occur, whether wider evidence budgets help, and what each approach costs. The [results](RESULTS_AND_FINDINGS.md) follow the same questions. The [architecture](ARCHITECTURE.md) describes the application and source provenance.

## How does retrieval design affect grounded answers?

### Corpus and question design

The **Station Returns** study used synthetic reports prepared with OpenAI Codex assistance, including deterministic template-generated text. The [Orchard Relay demonstration](BENCHMARKS.md) uses different reports and questions.

The small corpus contains 64 fictional operational reports and 27,273 source tokens under `cl100k_base`. The large corpus contains the same 64 reports with identical source bytes, IDs and offsets, plus 112 synthetic distractors. It contains 176 reports and 106,296 source tokens. The shared pool comprises 24 authored reports, 36 template-generated reports and four companion notices. Recurring templates and reporting conventions made the experiment controllable and limit how closely it represents production data. The two layouts contain 100 and 324 original dense passages, respectively. Each has an original dense index, a contextual index and an isolated graph index.

The held-out set comprises 24 questions, 18 answerable and six unanswerable. It covers factual paraphrase, exact identification, disambiguation, temporal or source precedence, dependent joins, cross-document synthesis, missing details and missing links. Evaluators verified answerability at both sizes and annotated required evidence groups as complete alternatives in canonical source coordinates. The corpus, question sets, references, model and prompt settings, budgets and scoring rules were frozen before evaluation. The retrieval and reader paths received source text and questions. Evaluator references, gold spans and individual judgments stayed separate from those paths.

### Configuration and limits of optimisation

| Setting | Retained configuration |
| --- | --- |
| Original dense chunking | 500-token windows with 64-token overlap |
| Embedding model and dense search | `text-embedding-3-small`, 1,536 dimensions, exact cosine distance, depth 30 |
| Hybrid and Contextual | Dense and BM25 depth 30 per list, RRF constant 60. BM25 uses `k1=1.5`, `b=0.75` and `epsilon=0.25`. |
| GraphRAG | LightRAG 1.5.8 retrieval-only Mix, `top_k=30`, `chunk_top_k=30`, reranking disabled, native 500-token windows with 64-token overlap and verified original-span mapping |
| Agentic Hybrid | Hybrid settings, one assessment, at most one follow-up and round fusion at depth 30 per round |
| Model roles | GPT-6 Luna for shared reading, contextual prefixes and Graph language operations. GPT-6.1 Terra for agent assessment. |
| Shared reader | Same frozen prompt and structured answer contract 2, five original passages and 3,000 serialized evidence tokens, low reasoning, up to 1,024 output tokens including reasoning |

Fused lists can exceed 30 candidates. GraphRAG uses its own search limits and chunk boundaries. Contextual generates prefixes at build time and Agentic Hybrid pays for a separate assessment at query time. The common packer and reader control the final evidence allowance, while upstream work differs. The comparison therefore measures **whole pipelines** under the `expanded-mixed-v1` model profile.

We tried one alternative on eight exploration questions, increasing configured retrieval depths from 30 to 45. Both settings produced 59/60 grounded successes and 20/20 correct abstentions. All 60 answerable pairs tied. The deeper setting did not advance.

The defaults failed validation on eight other questions. Only 77/80 responses passed the format and citation checks. The three rejected responses and exact rejection reasons were unavailable. The protocol required all 80 to pass before grading, so there is no validation quality score. The held-out comparison proceeded with **exploration-selected, unvalidated defaults**. Its shared answer contract also rejected duplicate JSON keys, a check added after validation. The comparison cannot establish any benefit from tuning.

The held-out evaluation ran each question once per method and corpus size, for 240 scheduled outcomes. The large corpus ran first, with rotating method starts at each size. Running sizes in a fixed order leaves possible order and cache effects mixed with corpus size. No new index builds were included in the query run. Earlier closed-book, full-document and reference-evidence controls used Terra on a different eight-document corpus and question set. Those controls were not repeated on the expanded benchmark.

### Paired analysis

The five prespecified grounded contrasts are Hybrid minus Vector, Contextual minus Hybrid, Agentic Hybrid minus Hybrid, GraphRAG minus Vector and GraphRAG minus Hybrid. For each contrast, pair binary success on the same question and corpus size, counting invalid responses as unsuccessful. Average the two size differences within each question, then weight the 18 answerable questions equally. The two-sided exact sign-flip test uses inclusive absolute tails and assumes exchangeable paired difference signs. Holm adjustment controls the family of five at 0.05.

Descriptive marginal 95% percentile intervals use 10,000 bootstrap samples of question clusters with replacement, carrying both sizes together. The analysis uses seed 940271, shared draws across contrasts and linear interpolation. Abstention, scale effects and fine-family comparisons are descriptive. The repeated size and method observations do not increase the number of unique questions.

## Where do evidence and answer failures occur?

### How are answers and evidence scored?

The [evaluation metrics guide](EVALUATION_METRICS.md) gives the formulas, a worked example and the differences between the historical scoring rubric and the public worksheet.

| Measure | Definition and denominator |
| --- | --- |
| Fully grounded success | A mechanically valid answer with correct and complete required components and cited delivered original evidence for every material claim. Reported over all scheduled answerable positions, including failures and invalid responses. |
| Evidence-group Recall@5 | For each answerable outcome, count each required group once if the first five unique passages cover one complete verified alternative. Original coordinate coverage can combine continuous spans within a source. Divide by required groups, then average the case-level recalls. |
| Passage Precision@5 | Number of relevant passages in the first five unique slots divided by five. A passage must directly answer the question or supply a necessary link. Empty slots receive no credit. Unjudged slots give a lower bound when treated as nonrelevant and an upper bound when treated as relevant. The full held-out relevance pool was judged. |
| Complete evidence | Report the fraction of answerable positions with all evidence groups covered in the full ranking and, separately, in the original passages actually delivered to the reader. |
| Answer and citation reliability | Report full correctness, required component completeness and false abstention on scheduled answerable positions. Citation precision uses supporting claim–citation pairs divided by judged pairs. Citation completeness uses supported material claims divided by judged material claims. Assess unsupported material claims separately from citation membership. |
| Correct abstention | A valid, explicit abstention on an unanswerable question, scored over all scheduled unanswerable positions. Count contract violations as unsuccessful. |

**AI-only adjudication replaced the planned manual review.** Two AI passes assessed substantive held-out answers with method and schedule labels hidden. Before reconciliation they agreed on grounding for 153/158 substantive answers to answerable questions and on the exact citation-support pattern for 132/183 substantive responses overall. Reconciliation preceded unblinding. Final scoring used 183 substantive answer judgments and 414 pooled relevance decisions.

The separate development trial used two masked AI reviews and independent reconciliation for 222 substantive responses and 172 pooled relevance decisions. Neither evaluation had human adjudication. Reviewers can share systematic errors. The statistical analysis treats the reconciled judgments as fixed and cannot account for those errors.

For the retained-evidence diagnosis, compare the full candidate ranking, the serialized reader context and the frozen answer and citation judgments. Classify a missed grounded answer as lacking a required group in the full ranking, losing a group during selection, or failing with complete evidence delivered. For unsuccessful negatives, distinguish unsupported claims, supported statements without explicit abstention and mechanically rejected outputs. This diagnostic is observational.

## Does a larger evidence budget help?

| Design | Inputs and comparison | What it measures |
| --- | --- | --- |
| Retrospective evidence replay | Apply the original packer to the retained held-out rankings and reproduce the original 240 contexts. Replay 15 combinations of passage ceilings (5, 10, 15, 20 and 25) and token ceilings (3,000, 6,000 and 9,000). | Complete original evidence in the context and context size. No new answers were generated. |
| Exploratory development reader-budget trial | Run 12 separate development questions, eight answerable and four unanswerable, across all five methods and both sizes. Reuse one audited ranking per question, method and size across 5/3,000, 10/3,000 and 10/6,000. | Evidence coverage, grounded answers, abstention, contract validity, citation support and resource use. |

An AI-assisted review with scripted checks screened 70 candidate questions for overlap with earlier evaluations. The 12 selected questions covered six types of challenge. Some reused sources with different evidence chains. This purposive sample tests specific failure modes and cannot estimate their prevalence.

The reader, prompt, indexes and retrieval settings were fixed. Agentic Hybrid kept its original assessment budget. The experiment captured 120 rankings and ran 360 reader positions. Within each method and size, all six budget orders occurred twice. Each budget has 80 answerable and 40 unanswerable observations from eight and four distinct questions respectively.

The trial used predefined practical thresholds for deciding whether a wider budget warranted independent confirmation.

| Check | Shared budget compared with baseline |
| --- | --- |
| Grounding | At least eight net gains in 80 attempts, net gains on at least three distinct questions and no net loss at either size. |
| Abstention and validity | Neither pooled count may fall. Each method may lose at most one correct abstention and add at most one invalid response. |
| Citations | Answerable citation completeness may fall by at most five percentage points. The number of negative responses with unsupported claims may not increase. |
| Resources | Ordinary-input end-to-end modeled cost at most 2× baseline and reader p95 latency at most 1.5× baseline. |

If both alternatives passed, the 6,000-token setting also needed four net gains across at least two questions over ten passages at 3,000 tokens, with the same reliability and resource checks. For a method-specific investigation the threshold was three net gains in 16 attempts across at least two questions, no net loss at either size, no decline in abstention or validity, and the same citation and resource checks.

## What do the methods cost?

Both cost columns are estimates using the [frozen Standard rates](../src/rag_lab/pricing.py) of 29 December 2026. No provider invoice was reconciled. **Observed** uses recorded ordinary input, cache reads, timed cache writes and output. **Ordinary input** reprices all language-model input at the ordinary rate while holding operations, tokens and outputs fixed. Zero-charge input counts contribute to request totals.

Held-out query latency uses native monotonic end-to-end time, including connection, index receipt checks, retrieval, packing, reading, validation and cleanup. Median and nearest-rank p95 summarize 48 attempts per method. Development reader latency starts after ranking. The development campaign pays for one ranking per block. Each hypothetical single-budget cost estimate assigns that same ranking cost to its budget.

Cost per grounded success divides spend on all attempted answerable positions by grounded successes and is undefined at zero successes. Index build metrics are reported separately without amortisation. The build table covers six successful construction runs. Its float32 vector payload excludes the physical disk overhead of tables, indexes, text, graphs and caches.
