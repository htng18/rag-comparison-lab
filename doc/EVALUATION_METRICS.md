# Evaluation metrics for retrieval-augmented generation

**Did the system find the evidence, give it to the reader and use it correctly?** Those are three separate questions. In the [held-out comparison](RESULTS_AND_FINDINGS.md), Hybrid found every required evidence group in **36 of 36** answerable rankings. The reader received every group in **34 of 36** cases and produced **30 of 36** grounded answers. A retrieval score alone would hide both losses.

The reader is the model that writes the answer. This guide follows one response from the search results to the final score. You can [work through the example](#a-worked-example), [interpret paired results](#comparing-methods) or [reproduce the calculations](#reproducing-the-metrics).

## What each measurement tells you

| Question | Measurement | What to inspect when it goes wrong |
| --- | --- | --- |
| Did search find useful material? | Evidence-group Recall@5, passage Precision@5, full-ranking coverage | Missing facts, low ranks and plausible distractors |
| What reached the reader? | Complete evidence in the delivered context | Which passages the count and token budgets admitted |
| Did the answer give the right facts and cite support? | Claim correctness, required components, citation support, grounded success | Omissions, contradictions, unsupported additions and the cited originals |
| Did it respond appropriately? | Answer contract, correct and false abstentions, outcome counts | Whether the question was answerable, whether the model abstained and whether a response survived validation |
| What resources did it use? | Latency, requests, tokens, build and query costs | Slow stages, cache history, extra searches, failed attempts and missing usage |

### Choose the denominator first

A **position** is one scheduled combination of question, corpus size and method under a particular configuration. A question appears more than once. The following counts apply to the full schedules at one reader budget.

| Panel | Distinct questions | Answerable positions per method | Unanswerable positions per method | All five methods |
| --- | ---: | ---: | ---: | ---: |
| Station Returns held-out comparison | 18 + 6 | 36 | 12 | 240 |
| Public Orchard Relay comparison | 4 + 2 | 8 | 4 | 60 |
| Exploratory reader-budget trial, per budget | 8 + 4 | 16 | 8 | 120 |

The first number in each question count is answerable and the second is unanswerable. Each panel uses two corpus sizes. The development trial repeated the same 120 positions at three budgets. The separate [evidence replay](RESULTS_AND_FINDINGS.md#retrospective-evidence-replay) repacked saved rankings without generating new answers.

For one method or reporting group, let $A$ and $U$ be the scheduled answerable and unanswerable positions. Let $R$ be the subset of $A$ with an observed ranking in the public report. Letters inside vertical bars denote counts. The indicator $\mathbf{1}[P]$ is 1 when condition $P$ holds and 0 otherwise.

- **Answer outcomes** use the full scheduled denominator for the relevant question type. A failed attempt earns no success.
- **Retrieval metrics** use $R$. The public report shows `answerable_rankings` as observed over scheduled. An observed empty ranking scores zero coverage. An absent selection event leaves coverage unobserved, even if a query was attempted.
- **Citation measures** pool judged claims or claim–citation pairs. **Timings** use observed durations. **Costs** sum known usage, with completeness reported separately.

A count pair such as `[3, 4]` means three successes in four opportunities. A zero denominator means the rate is undefined. A displayed `0/0` is no evidence about performance. Check `schedule_complete`, `dispositions` and the relevant denominators before ranking methods.

## A worked example

This fictional weaving workshop is independent of both benchmark corpora.

**Question** — Which loom produced sample W9, and what width was that loom set to for the run?

**Reference answer** — Loom L2 produced W9. L2 was set to 80 cm for that run.

The two required answer components are the loom identity and its width setting. Evidence group **G1** establishes the link from W9 to L2. **G2** establishes the width for the same loom and run. Each group has one acceptable source sentence here.

| Rank and ID | Original passage | Relevant? | Delivered? |
| --- | --- | --- | --- |
| 1 · P1 | Sample W9 was woven on loom L2 during run 16. | Yes, G1 | Yes |
| 2 · P2 | Loom L4 was set to 90 cm during run 16. | No | Yes |
| 3 · P3 | During run 16, loom L2 was set to 80 cm. | Yes, G2 | No |
| 4 · P4 | Sample W8 used blue yarn. | No | No |
| 5 · P5 | The workshop opens at eight. | No | No |

For this example, set a **two-passage limit** and enough tokens for either passage. The packer admits P1 and P2. The example uses short IDs in place of the real passage identifiers.

```json
{
  "answer": "Loom L2 produced W9. It was set to 80 cm for that run.",
  "citations": ["P1", "P2"],
  "abstained": false
}
```

| Check | Calculation | Result |
| --- | --- | --- |
| Recall@5 and Precision@5 | Both groups found, two useful passages in five slots | 2/2 and 2/5 |
| Full ranking and delivered evidence | Both groups in the ranking, only G1 delivered | 1/1 complete ranking, 0/1 complete context |
| Mechanical validity | Both IDs were delivered and the answer meets the contract | 1 valid, 0 invalid |
| Correctness and components | Both statements are true against the originals. Both requested facts appear. | 1/1 fully correct, 1/1 component-complete |
| Citation precision | Two claims crossed with two citations. Only the first claim paired with P1 has support. | 1/4 |
| Citation completeness | One of two claims has support. The other is unsupported. | 1/2 |
| Grounded success | The correct width lacks cited support | 0/1 |
| False abstention | The model answered an answerable question | 0/1 |

There is no unanswerable question in this example, so correct abstention is undefined. The answer text alone cannot tell us the latency or cost.

**Change one condition.** Admit P3 as well and cite P1 and P3 for the same answer. Citation precision becomes 2/4 because each passage supports a different claim. Citation completeness becomes 2/2 and grounded success becomes 1/1. Delivering P3 while leaving the original citations unchanged would repair context coverage alone.

## Retrieval and evidence selection

### What counts as a covered group?

A required group can have alternative ways to prove the same fact. One alternative might require both a register entry and a correction. Another might be a single consolidated notice. For a passage set $S$, $H_g(S)$ indicates whether **at least one** alternative for group $g$ has **every** required source interval covered.

```math
H_g(S)=\max_{a\in\mathcal A_g}\ \min_{e\in a}\mathbf{1}[e\text{ is covered by }S],
\qquad
C_i(S)=\frac{\sum_{g\in G_i}H_g(S)}{|G_i|}.
```

Here $G_i$ is the set of required groups for position $i$ and $\mathcal A_g$ contains the alternatives for group $g$. A group counts once, even if three passages prove it. The scorer matches original document identity, source digest and character offsets. Intervals $[10,20)$ and $[20,30)$ from the same original cover $[10,30)$. Starting the second interval at 21 leaves a gap. A similar sentence in a different document cannot fill that gap.

$C_i$ describes the fraction covered. The report uses this fraction for top-five recall and checks for **all** groups at the other two points. It does not publish a separate mean fraction for delivered groups. An annotated group can miss an equally useful passage outside the accepted alternatives.

**Code** — [`reference_groups` and `source_evidence`](../benchmark/score.py) resolve original text. [`Passage.span`](../src/rag_lab/documents.py) identifies exact duplicates. [`covered_groups`](../src/rag_lab/benchmark.py) implements the interval and alternative tests.

### Recall and precision at five

Write $L_i$ for the full recorded candidate list after removing duplicate original spans in rank order. $T_i$ contains its first five unique spans, or fewer if fewer exist. Overlapping spans with different boundaries remain distinct. The full ranking is limited to what the retriever returned.

```math
\operatorname{Recall@5}=\frac{1}{|R|}\sum_{i\in R} C_i(T_i).
```

**Recall@5** asks how much of each question's evidence appears early. Higher is better. With 1/1 group for one question and 1/3 for a second, mean recall is $(1+1/3)/2=2/3$. Pooling the groups would give 2/4 and overweight the more complex question. High recall can coexist with many distracting passages.

**Precision@5** asks how many of the five slots directly answer the question or provide a necessary link. A reviewer labels each returned passage. For $r_i$ relevant and $u_i$ unjudged passages, the lower and upper bounds are

```math
P_i^-=\frac{r_i}{5},\qquad P_i^+=\frac{r_i+u_i}{5}.
```

Average each bound separately over $R$. With two relevant, one irrelevant and one unjudged passage returned, the fifth slot is empty. The bounds are 2/5 and 3/5. Higher precision means more useful slots. A concise, sufficient one-passage answer can still yield 1/5. The gap between the bounds comes from missing labels. It says nothing about sampling uncertainty.

**Code** — [`observations`, `measure` and `aggregate`](../benchmark/score.py) calculate `mean_recall_at_5` and, with a worksheet, `mean_precision_at_5_bounds`. [`precision_bounds`](../src/rag_lab/benchmark.py) fixes the denominator at five.

### Complete ranking and complete delivery

Let $D_i$ contain the passages recorded in the evidence selection event. In the held-out study the audit confirmed delivery. In an Orchard Relay run, `complete_delivered` measures the prepared context even if the reader call later fails. For each set, the numerator counts positions where **every group** is covered.

```math
\text{Full ranking}=\frac{\sum_{i\in R}\mathbf{1}[C_i(L_i)=1]}{|R|},
\qquad
\text{Full evidence}=\frac{\sum_{i\in R}\mathbf{1}[C_i(D_i)=1]}{|R|}.
```

Higher is better for both. Suppose four rankings were observed in five scheduled answerable positions. Three rankings contain every required group, but only two delivered contexts do. Report rankings 4/5, complete ranking 3/4 and full evidence 2/4. The missing ranking remains visible.

The default packer tries whole passages in order, skips duplicates and skips a passage if the serialized context would exceed 3,000 tokens. It stops after five accepted passages or at the end of the list. A shorter passage beyond rank five can fit after a skip. Consequently, top-five and delivered coverage can differ even at a five-passage limit.

**Code** — [`select_evidence` and `assemble_evidence`](../src/rag_lab/evidence.py) implement packing. [`source_evidence`, `observations` and `aggregate`](../benchmark/score.py) verify the recorded payload and compute `complete_ranking` and `complete_delivered`.

### Locating a failure

For each missed grounded answer, check the ranking first, then the context, then the answer. In the [published failure analysis](RESULTS_AND_FINDINGS.md#where-do-evidence-and-answer-failures-occur), 5 of 38 misses lacked complete ranked evidence, 19 lost a required group in packing and 14 failed despite complete delivery. The historical audit found that every grounded success had complete evidence. For a new run, classify individual outcomes before pooling. Subtracting totals alone can misclassify a success based on evidence outside the annotated alternatives. Keep missing traces and operational failures separate.

Three additional diagnostics help interpret the published results. The public comparison does not calculate them as separate summary scores.

- **First complete rank.** Find the shortest prefix covering all groups by applying [`covered_groups`](../src/rag_lab/benchmark.py) at successive ranks. In the workshop example, the second group first appears at rank 3, so the earliest complete prefix has length 3. Earlier is generally preferable. No rank exists if the list never becomes complete.
- **Graph provenance.** Count returned graph candidates mapped to verified original spans over all returned candidates. If all ten map, the result is 10/10 even when only one is relevant. High mapping coverage establishes traceability. See [`map_graph_chunks` and `verify_graph_hits`](../src/rag_lab/graph_provenance.py).
- **Agent follow-up frequency.** Count invocations with a second search over all Agentic Hybrid invocations. Two follow-ups in eight runs give 25%. More follow-ups can add cost and do not establish a benefit. See [`retrieve_agentic`](../src/rag_lab/agentic.py).

## Answer quality and grounding

For an answerable position, first check that the response is valid and substantive. An abstention, rejection or missing response gets zero for each of the three indicators below. For a substantive answer, the reviewer checks the required components and splits the answer into material factual claims, including extra claims that could change the reader's understanding.

### Three different success tests

| Public report field | Count one success when… | Worked example and interpretation |
| --- | --- | --- |
| `fully_correct` | Every material claim is judged correct against the reference and originals. | “L2 produced W9” alone states a true fact. It passes this test but omits the width. |
| `complete_components` | Every required component is supplied correctly. | Giving L2 and 80 cm plus a false claim about the yarn passes the component test and fails correctness. |
| `grounded` | Both tests pass and every material claim has at least one supporting cited passage. | The original two-passage response passes both content tests but fails grounding. |

Let $F_i$ and $K_i$ denote the first and second indicators. Let $S_i$ indicate that every material claim has cited support. The primary outcome is $Y_i=F_i K_i S_i$. For all three rates, higher is better.

```math
\text{Fully correct}=\frac{\sum_{i\in A}F_i}{|A|},\quad
\text{Component complete}=\frac{\sum_{i\in A}K_i}{|A|},\quad
\text{Grounded success}=\frac{\sum_{i\in A}Y_i}{|A|}.
```

Across the two table variants and the original workshop response, the public counts would be 2/3 fully correct, 2/3 component-complete and 0/3 grounded. A partially correct answer with one true and one false required fact fails all three. The public scorer gives no fractional credit for a partly completed response.

**Historical scoring difference.** The held-out evaluation used an overall correctness judgment of 0, 0.5 or 1. A score of 1 required all components. The published “Fully correct” count includes only full-credit answers. The historical component fraction was the number supplied correctly divided by the number required, with only a fraction of 1 counting as complete. One correct component out of two gives 0.5 component coverage. It does not determine the evaluator's overall correctness grade. The current public `fully_correct` test evaluates the claims actually made, so read it alongside `complete_components`.

Grounding tests the cited evidence for the answer. The scorer does not add a separate requirement that every annotated evidence group be retrieved. Conversely, retrieving every group cannot guarantee a grounded answer.

**Code** — [`worksheet`, `measure`, `report` and `aggregate`](../benchmark/score.py) define the public tests. The [published results](RESULTS_AND_FINDINGS.md) report the historical full-credit counts carried in [`answerable_quality`](../publication-aggregates.json). [`render_published`](../benchmark/render.py) reads these counts without rejudging the answers.

### Citation validity and citation support

**Citation validity** is a pass/fail condition in the response contract. In a substantive RAG response, the list must contain at least one ID, the IDs must be distinct and every ID must belong to the delivered passages. With P1 and P2 delivered, `["P1", "P2"]` passes. Both `["P1", "P1"]` and `["P3"]` fail. The public report counts invalid responses across all contract checks. It does not calculate a standalone fraction of valid IDs or validate the meaning of inline citation markers.

For each valid substantive answer $i$, let $M_i$ be the material claims and $J_i$ the distinct structured citations. Let $B_{ic}$ be the subset of those citations that the reviewer finds support claim $c$. The public scorer pairs each claim with every citation on that answer. The following sums pool substantive **answerable** responses.

```math
\text{Citation precision}=
\frac{\sum_i\sum_{c\in M_i}|B_{ic}|}{\sum_i |M_i|\,|J_i|},
\qquad
\text{Citation completeness}=
\frac{\sum_i\sum_{c\in M_i}\mathbf{1}[|B_{ic}|>0]}{\sum_i |M_i|}.
```

- **Precision** measures how often a judged claim–citation pair supports the claim. Higher is better for comparable claim and citation structures. Two claims supported by separate sources can score 2/4 even when both sources are necessary.
- **Completeness** measures how many claims have some cited support. Higher is better. In the original example, adding another citation that supports only the first claim leaves completeness at 1/2. An omitted fact generates no claim, so check required components as well.
- **Unsupported claims** equal material claims minus claims with support. Lower is better. Two unsupported claims in one response contribute two to the public claim count and one to the development trial's count of affected negative positions. The latter uses all 40 scheduled unanswerable positions per budget as its denominator.

Pooling matters. Add one single-claim, single-citation supported answer to the original example. Precision becomes $(1+1)/(4+1)=2/5$ and completeness becomes $(1+1)/(2+1)=2/3$. An average of per-response percentages would differ. The historical precision denominator is the number of **judged pairs**. Historical records could specify claim attachments, while the public worksheet always uses the entire answer-level list.

**Code** — [`validate_answer`](../src/rag_lab/evidence.py) checks the contract. [`load_run`, `measure` and `aggregate`](../benchmark/score.py) bind the answer to its trace, check supporting IDs and produce `citation_precision_answerable`, `citation_completeness_answerable` and separate unsupported claim totals for each question type.

## Abstention and reliability

Answerability comes from the reference corpus. Failure to retrieve the necessary passage does not turn an answerable question into an unanswerable one. A valid explicit abstention has `abstained` set to `true`, no non-whitespace answer text and an empty citation list. Let $Z_i$ be 1 only for such a response.

```math
\text{Correct abstention}=\frac{\sum_{i\in U}Z_i}{|U|},
\qquad
\text{False abstention}=\frac{\sum_{i\in A}Z_i}{|A|}.
```

If three of four unanswerable questions receive valid abstentions, correct abstention is 3/4. Higher is better. If two of ten answerable questions receive them, false abstention is 2/10. Lower is better. Always read the two together. A model that always abstains can score perfectly on the first and fail every answerable case.

On an unanswerable question, a plausible substantive answer, a supported but nonresponsive fact, and a malformed refusal all earn zero correct abstention credit. Reviewers still record claims for valid substantive answers to those questions. Their unsupported claims are counted separately from answerable citation ratios.

### What happened to each scheduled response?

| Disposition | Meaning | Effect on the report |
| --- | --- | --- |
| `valid` | Contract accepted an answer or explicit abstention | Eligible for the corresponding outcome. Factual support still needs review. |
| `invalid` | Recorded rejection, such as a duplicate citation or malformed answer | Counts as an invalid response and earns no success. |
| `failed` | Recorded operational failure | No success. Recorded rankings, timings and known costs can still contribute. |
| `interrupted` | The launcher recorded an interruption, or the position directory exists without a result record | No success. The scorer retains usable trace observations. |
| `unstarted` | A planned position has no directory | No success, no observed ranking or latency and no request cost. |

**Mechanical validity** checks whether the response can be used. The public report gives disposition counts. To express scheduled validity as a fraction, divide valid positions by all scheduled positions. For ten positions with seven valid, two invalid and one interrupted, the valid share is 7/10 and the invalid share is 2/10. They need not sum to one. Higher validity and fewer invalid responses are preferable. Neither measures truth. In the published comparison all 240 positions reached a contract decision, with 235 valid and five invalid.

`schedule_complete` is true when every position is valid or invalid. It permits rejected responses. Inconsistent source identities or answer fingerprints can instead halt scoring. They must be resolved before interpreting the report.

**Code** — [`capture` and `execute`](../benchmark/run.py) retain the schedule and outcomes. [`validate_answer` and `record_answer_rejection`](../src/rag_lab/evidence.py) enforce the answer contract. [`load_run`, `observations`, `aggregate` and `summarize`](../benchmark/score.py) account for dispositions, abstention and incomplete schedules.

## Time, usage and cost

### Latency

Sort the $n$ observed durations for one timer as $t_1\leq\cdots\leq t_n$. The median is the middle value for odd $n$ and the average of the middle two for even $n$. The 95th percentile uses the one-based nearest rank.

```math
\operatorname{median}(t)=\frac{t_{\lfloor(n+1)/2\rfloor}+t_{\lceil(n+1)/2\rceil}}{2},
\qquad
p_{95}=t_{\lceil0.95n\rceil}.
```

For 1, 2, 4 and 9 seconds, the median is 3 seconds and p95 is 9 seconds. Lower is faster. With only four timings the slowest observation determines p95. Missing timers are excluded separately and an empty series has no quantile. Check `observed` before comparing.

| Timer | Scope | Interpretation |
| --- | --- | --- |
| `end_to_end` | Native run through cleanup, including connection and index checks | Query time experienced inside the lab process. It excludes external scheduling. |
| `retrieval_and_packing` | Search through evidence selection, including any agent assessment and follow-up search | A slow value can reflect model work as well as local ranking. |
| `reader_generation` | Recorded provider duration for `generate_answer` | Excludes the separate input count. The development reader-budget timer starts after ranking and has a different scope. |

The published operation table also separates reader input counting and unallocated trace time. For a 3.0 s trace with 0.5 s retrieval, 0.2 s counting and 2.0 s generation, the residual is 0.3 s. Compute residuals per attempt before taking quantiles. Operation medians generally do not add to the end-to-end median.

**Code** — [`open_run`](../src/rag_lab/run_log.py), [`_ask`](../src/rag_lab/cli.py) and [`Meter.request`](../src/rag_lab/provider.py) emit the timings. [`observations` and `aggregate`](../benchmark/score.py) summarize them.

### Requests, tokens and storage

Counts below are totals over the stated attempts or builds. No division by the number of questions is implied.

| Quantity | Calculation and example | How to read it |
| --- | --- | --- |
| API requests | Count provider attempts. One embedding, one reader input count and one generation give three requests. | Fewer requests reduce calls at the same workload. Failed attempts and zero-charge counts still count. |
| Reported inference tokens | Sum reported input plus output across provider results. An embedding of 20 tokens, an input count and a generation using 900 input and 80 output give 1,000 tokens. | Lower usage usually reduces work. The count endpoint adds no inference tokens. Cached input and reasoning tokens are already included in their respective totals. |
| Serialized evidence tokens | Tokenize the exact evidence array, including IDs and formatting. A 2,940-token context fits a 3,000-token cap. A proposed 3,020-token array does not. | More space can improve coverage but also admit distractors. This excludes the rest of the reader prompt. |
| Nominal vector bytes | Number of stored vectors × dimensions × 4 for float32. Ten 1,536-dimensional vectors use 61,440 bytes. | Lower requires less vector storage. Graph entities and relations can add vectors. This estimate excludes text, tables, indexes and disk overhead. |

[`Usage.total_tokens` and `Meter.summary`](../src/rag_lab/provider.py) separate reported usage from budget accounting. [`observed_cost` and `aggregate`](../benchmark/score.py) report known totals. Missing records can make them incomplete. [`assemble_evidence`](../src/rag_lab/evidence.py) counts context tokens. [`render_published`](../benchmark/render.py) displays the [published build measurements](../benchmark/published_table_inputs.json). The live report does not measure physical storage.

### From model usage to dollars

Costs are modeled USD at the [bundled Standard rates](../src/rag_lab/pricing.py). For one request, multiply the tokens in each disjoint category $k$ by the applicable rate in USD per million, then sum.

```math
c_j=\frac{\sum_k n_{jk}r_{jk}}{10^6}.
```

For generation, separate ordinary input, cache reads, 30-minute writes, 12-hour writes and output. The ordinary-input sensitivity instead charges all language-model input at the ordinary rate, leaving output and operations unchanged. Embeddings use their own rate. Valid input-count operations cost zero.

For example, 1,000 Luna input tokens including 200 cache reads, no writes and 100 output tokens cost $(800\times0.10+200\times0.01+100\times0.50)/10^6$, or **USD 0.000132**. Repricing all input as ordinary gives **USD 0.000150**. This sensitivity holds the workload fixed. It cannot predict what the cache will contain next time.

| Cost | Numerator and denominator | Worked example | Limits |
| --- | --- | --- | --- |
| Index construction | Sum request costs for the specified builds, with no query denominator | 50,000 embedding tokens at USD 0.02 per million cost USD 0.001 | Report successful builds and interrupted attempts separately. A reused index does not measure cold construction. |
| Query cost | Sum costs of all attempted queries, including unanswerable cases and failures with known usage | Two answerable attempts cost USD 0.003 and 0.002. One unanswerable attempt costs USD 0.001. Total USD 0.006. | Report build costs separately. Different mixes of questions, model roles or cache hits can change the ordering. |
| Cost per grounded answer | Spend on **all attempted answerable** queries divided by grounded successes | If only the first answerable attempt succeeded, the ratio is USD 0.005/1. The unsuccessful attempt still cost USD 0.002. | Undefined with zero successes or incomplete answerable pricing. Available only with reviewed outcomes. |

Lower spend is preferable for comparable quality and workload. Build costs are unamortized. Vector, Hybrid and Agentic Hybrid share the original dense index. Charging three separate builds would overstate the cost of running all five methods together. For construction time, sum native durations of the included builds. Two sequential builds of 12 and 18 seconds contribute 30 seconds of recorded build time, excluding separate setup.

In the development trial, each ranking was paid for once and reused for three reader budgets. Each hypothetical single-budget estimate includes the shared ranking cost plus that budget's reader cost. Divide the alternative by the baseline to get a cost or latency ratio. For example, 2.2 s divided by 2.0 s gives a p95 ratio of 1.10, a 10% increase. Adding the three hypothetical costs would count the ranking work three times.

The trace ledger matches attempts to results and checks model, tier and usage. Read `known_spend_usd` alongside `spend_complete`. An unmatched attempt can leave known spend unchanged while making the total uncertain. A complete answerable ledger can still yield `usd_per_grounded` when only an unanswerable attempt lacks pricing. Caps, known charges and provider invoices describe different quantities.

**Code** — [`estimate_request_cost`, `price_provider_result` and `reconcile_build_prices`](../src/rag_lab/benchmark.py), [`generation_price`](../src/rag_lab/pricing.py) and [`observed_cost`, `aggregate` and the `build-cost` command](../benchmark/score.py).

## Comparing methods

### Pair the same questions

Compare the two methods on the **same question and corpus size**. A challenger wins when it grounds the answer and the reference method does not. It loses in the reverse case. Both succeeding and both failing are ties. The public [`paired_grounded` function](../benchmark/score.py) reports wins, ties and losses for shared answerable positions after review. A failed or unstarted attempt can affect those counts.

With six wins, 28 ties and two losses, the difference is $100(6-2)/36=11.1$ percentage points after rounding. These are the published Hybrid versus Vector counts. There were 36 pairs but only **18 distinct answerable questions**.

For question $q$ and size $s$, let $d_{qs}$ be the challenger's binary grounded outcome minus the reference method's. The historical analysis first averaged both sizes within each question, then weighted the $Q=18$ questions equally.

```math
d_q=\frac{d_{q,\mathrm{small}}+d_{q,\mathrm{large}}}{2},
\qquad \Delta=\frac{100}{Q}\sum_{q=1}^{Q}d_q.
```

A win at one size and a loss at the other contribute zero for that question. A win and a tie contribute 0.5 before averaging. With a balanced schedule the point estimate matches the pooled difference, but treating repeated observations as independent would change the uncertainty calculation.

### Uncertainty and multiple comparisons

The following procedures belong to the published held-out analysis. The public renderer reads the [paired estimates](../publication-aggregates.json) and [counts](../benchmark/published_table_inputs.json). It does not run new significance tests on Orchard Relay.

1. **Descriptive 95% confidence intervals.** Draw 18 question clusters with replacement, keeping both sizes and all methods together. Recompute the difference for each of 10,000 draws. Use the 2.5th and 97.5th percentiles with linear interpolation. The analysis used Python's `Random(940271)`, sorted question identifiers and the same draws for all five contrasts. Hybrid minus Vector was +11.1 points with an interval from −5.6 to +27.8. The resamples include both directions. These are marginal intervals, without a simultaneous coverage guarantee.
2. **Two-sided exact sign-flip test.** Under the null assumption that each paired question difference can independently exchange signs, enumerate the sign assignments to the question averages. The p-value is the fraction whose absolute sum is at least the observed absolute sum, including ties. For two differences of +0.5, two of four sign assignments are as extreme, giving $p=0.5$. A p-value measures compatibility with the null model. It does not give the probability that the challenger is better.
3. **Holm adjustment.** The five prespecified comparisons were Hybrid versus Vector, Contextual versus Hybrid, Agentic Hybrid versus Hybrid, GraphRAG versus Vector and GraphRAG versus Hybrid. Order their raw p-values from smallest to largest. For rank $j$ multiply by $5-j+1$, take the running maximum and cap at 1. Compare each adjusted value with 0.05 to control the chance of any false rejection in this family. For example, a smallest raw value of 0.012 becomes 0.060. None of the five published comparisons passed.

### Practical improvement

A team may need a minimum increase in grounded answers without sacrificing abstention, validity, citation support, cost or latency. The [development criteria](METHODOLOGY.md#does-a-larger-evidence-budget-help) required at least eight net gains in 80 answerable positions alongside other safeguards. Moving from 65 to 72 grounded answers yielded seven net gains. It missed the threshold even though the count rose. Conversely, failure to reach statistical significance does not establish equivalent performance.

Small synthetic panels, nested corpora and a single execution per condition limit generalization. Resampling questions cannot measure variability from repeated model calls. The historical answer evaluations used two masked AI passes with reconciliation. Agreement on 153 of 158 substantive answerable grounded decisions was higher than agreement on 132 of 183 exact citation-support patterns. These comparisons use different denominators. Agreement cannot rule out shared errors or replace a human reference judgment.

## Reproducing the metrics

Use the [reproducibility guide](REPRODUCIBILITY_GUIDE.md) for installation and the difference between offline checks and paid generation. The following steps use local files only after setup.

### 1. Verify the published summaries

Run `python3 -B publication_data.py verify` and [regenerate the published tables](REPRODUCIBILITY_GUIDE.md#verify-and-render-offline). [`verify`](../publication_data.py) checks aggregate identities. For example, Hybrid's 17/18 and 13/18 grounded results combine to 30/36. Reconstructing individual judgments or the question-level resampling requires separately held inputs.

### 2. Inspect a captured public run

Follow [Generate the comparison](REPRODUCIBILITY_GUIDE.md#generate-the-comparison) with an existing run and fresh output paths. [`load_run` and `comparison`](../benchmark/score.py) validate the schedule, captures and source spans. [`render_live` and `render_answers`](../benchmark/render.py) display the measured outcomes and references.

Open `tables.md` and `answers.md` in `results/orchard-charts/`. The default report calculates evidence coverage, abstentions, validity counts, latency, usage and known spend. **Unreviewed** means the scorer has made no decision about factual accuracy or citation support. Missing semantic scores are not zeroes.

### 3. Add optional judgments

Follow [answer quality scoring](REPRODUCIBILITY_GUIDE.md#optional-answer-quality-scoring) to create a worksheet, review relevance, components and claims, and pass `--judgments` to `check` and `report`. The reviewer decides which statements are material, correct and supported. The software verifies identifiers and computes counts, rates and paired outcomes deterministically from those decisions. Record who reviewed the answers and how disagreements were resolved. Disclose any AI assistance and its limitations.

### 4. Check the resource totals

Use [`build-cost`](REPRODUCIBILITY_GUIDE.md#optional-build-costs) on each native build trace. Keep the build ledger separate from the query report. Preserve the run plan, original traces and the matching worksheet if used.

For the experimental design, see [Research methodology](METHODOLOGY.md). For observed trade-offs and failure counts, see [Results and engineering findings](RESULTS_AND_FINDINGS.md).
