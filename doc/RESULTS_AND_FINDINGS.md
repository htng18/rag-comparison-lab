# Results and engineering findings

All five pipelines used the same answer reader on **Station Returns**. [Orchard Relay](BENCHMARKS.md) is a separate demonstration. The held-out comparison measures answers and resource use, the retrospective replay measures evidence coverage on those retained rankings, and the exploratory development trial measures new answers on a separate panel. See the [study designs and definitions](METHODOLOGY.md) and the [curated aggregate results](../publication-aggregates.json).

## How does retrieval design affect grounded answers?

Use the [metric definitions and worked example](EVALUATION_METRICS.md#a-worked-example) to read the coverage and answer columns. The [paired analysis explained](EVALUATION_METRICS.md#comparing-methods) shows how repeated questions affect the intervals and adjusted p-values.

![Grounded answers fell for every method on the larger corpus. All five descriptive 95% intervals for paired method differences include zero.](../figures/held-out.svg)

The chart uses A for Vector, B for Hybrid, C for Contextual, D for GraphRAG and E for Agentic Hybrid.

| Architecture | Grounded small / 18 | Grounded large / 18 | Combined / 36 | Correct abstention small / 6 | Correct abstention large / 6 | Complete ranking / 36 | Complete delivered / 36 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector | 14 | 12 | 26 | 4 | 1 | 33 | 28 |
| Hybrid | 17 | 13 | 30 | 4 | 2 | 36 | 34 |
| Contextual | 16 | 15 | 31 | 4 | 4 | 36 | 34 |
| GraphRAG | 14 | 10 | 24 | 1 | 4 | 34 | 25 |
| Agentic Hybrid | 17 | 14 | 31 | 3 | 4 | 36 | 35 |

Grounded answers fell from 78/90 on the small corpus to 64/90 on the large one. Complete contexts fell from 84/90 to 72/90. Contextual had the highest large-corpus count (15/18) and the smallest drop (one answer). Its margin over Hybrid swung from one fewer grounded answer to two more. This pattern is exploratory. The paired tests compare methods across both sizes and do not test differences in their response to growth. The larger corpus ran first, so order and corpus size are confounded.

Correct abstentions moved from 16/30 to 15/30. The pooled counts hide opposite shifts for Vector (4 to 1) and GraphRAG (1 to 4) on just six distinct negative questions. Of 240 responses, 235 passed the mechanical checks and five were rejected.

Each question type had only three examples. On dependent joins, GraphRAG grounded 1/3 at each size, Hybrid 3/3 small and 2/3 large, and Agentic Hybrid 3/3 at both sizes. GraphRAG mapped all 1,440 returned candidates across the study to original passages. A verifiable source can still rank too low to reach the reader.

| Method | Mean evidence-group Recall@5 | Mean passage Precision@5 | Fully correct / 36 | Complete required components / 36 | False abstentions / 36 | Claim–citation precision | Citation completeness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector | 83.3% | 27.2% | 27 | 28 | 8 | 68/94 | 58/62 |
| Hybrid | 97.2% | 31.7% | 30 | 30 | 2 | 85/116 | 72/75 |
| Contextual | 97.2% | 32.8% | 31 | 32 | 2 | 90/126 | 74/77 |
| GraphRAG | 76.4% | 27.2% | 25 | 25 | 8 | 75/97 | 59/61 |
| Agentic Hybrid | 97.2% | 31.1% | 31 | 33 | 1 | 94/126 | 76/79 |

Precision@5 bounds coincide because reviewers judged the entire relevance pool. Across substantive answers to answerable questions, 339/354 material claims had at least one supporting citation, but only 412/559 judged claim–citation pairs showed support. A claim can have one good citation and several irrelevant ones. The historical rubric paired each claim with the full citation list unless explicit attachments were available.

| Prespecified contrast | Small W/T/L | Large W/T/L | Paired grounded difference (pp) | Descriptive 95% interval (pp) | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid − Vector | 4/13/1 | 2/15/1 | +11.1 | −5.6 to +27.8 | 1.0000 |
| Contextual − Hybrid | 0/17/1 | 3/14/1 | +2.8 | −8.3 to +13.9 | 1.0000 |
| Agentic Hybrid − Hybrid | 0/18/0 | 2/15/1 | +2.8 | −5.6 to +11.1 | 1.0000 |
| GraphRAG − Vector | 1/16/1 | 0/16/2 | −5.6 | −19.4 to +5.6 | 1.0000 |
| GraphRAG − Hybrid | 1/13/4 | 1/13/4 | −16.7 | −36.1 to +2.8 | 0.9375 |

W/T/L gives wins, ties and losses for the first method in each contrast. Both contrasts involving large-corpus GraphRAG include one invalid answerable response as an unsuccessful outcome. None of the five contrasts established a directional advantage after Holm adjustment. The question-cluster intervals are descriptive. They leave both improvements and deterioration plausible.

## Where do evidence and answer failures occur?

![Of 38 held-out misses, five lacked ranked evidence, 19 lost evidence in packing and 14 failed after complete delivery.](../figures/evidence-failures.svg)

Of 180 answerable attempts, 142 were grounded. The other 38 point to three different checks.

- **Inspect the ranking.** All five rankings missing a required group came from the large corpus.
- **Inspect passage selection.** In 19 cases, the first rank at which all groups were present ranged from 6 to 23. Six losses occurred on the small corpus and 13 on the large one. Finding the omitted passages does not establish that including them would have fixed the answer.
- **Inspect the answer and citations.** The 14 failures after complete delivery involved just five questions. Nine confused scope or entities, two contradicted themselves, one contained a numerical error and two gave correct answers with incomplete citation support.

Of the 29 unsuccessful outcomes on negative questions, 17 made unsupported substantive claims, eight gave supported statements without the required explicit abstention, and four were rejected by the contract. Source interpretation failures included substituting another recorded measure for the requested fact, or treating one event time as a different event time. The held-out evaluation also had an inline-citation limitation. All three flagged inline IDs matched delivered passages and two were in the structured citation list. Individual inline claim attachments and support remained unverified. Raw texts of mechanically rejected responses are unavailable. The retained codes support mechanical counts without a semantic diagnosis of those responses.

The retained-evidence diagnosis found reader-stage failures with sufficient supplied evidence and variation across some identical serialized inputs. The observed confusions suggest risks from plausible competing facts. The design cannot isolate distractor causality, model-specific effects or the impact of changing citation or abstention instructions. Agentic Hybrid followed up in 12/48 held-out invocations, ten on unanswerable questions. Its one answerable net gain over Hybrid under the held-out schedule does not isolate the effect of the second search or assessment.

## Does a larger evidence budget help?

![Wider budgets increased evidence coverage in the held-out replay. In the separate development trial, GraphRAG grounding rose from 9/16 to 12/16 while correct abstentions fell from 7/8 to 5/8.](../figures/reader-budgets.svg)

### Retrospective evidence replay

The shared packer reproduced all 240 original contexts from saved rankings. With five passages fixed, raising the token ceiling alone changed none of them. All original contexts fit within 3,000 tokens. Of the 15 replay settings, the table shows the three also used in the separate development trial. Replay measured evidence coverage without generating answers.

| Replay budget | Complete evidence, all methods / 180 | GraphRAG complete / 36 | Median serialized evidence tokens, all 240 contexts |
| --- | ---: | ---: | ---: |
| 5 passages / 3,000 tokens | 156 | 25 | 2,072 |
| 10 / 3,000 | 163 | 29 | 2,917 |
| 10 / 6,000 | 167 | 31 | 4,140 |

GraphRAG contributed four of the seven additional complete contexts at 10/3,000 and six of 11 at 10/6,000. Its large-corpus count moved from 10/18 to 13/18 and 14/18. A wider budget cannot supply evidence missing from the ranking.

### Exploratory development reader-budget trial

The exploratory development reader-budget trial generated new answers using 12 independently screened development questions, eight answerable and four negative. Every question-method-size block captured one audited ranking and reused it for the three reader budgets. Each of the six budget orders occurred twice per method and size. The trial recorded 120 rankings and 360 reader outcomes, including invalid responses. Reader sampling and caching can still affect the result.

| Development budget | Grounded / 80 | Complete evidence / 80 | Correct abstention / 40 | False abstention / 80 | Invalid / 120 | Reader p95, seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 5 / 3,000 | 65 | 65 | 31 | 13 | 7 | 1.985 |
| 10 / 3,000 | 70 | 70 | 32 | 9 | 4 | 2.105 |
| 10 / 6,000 | 72 | 74 | 30 | 5 | 7 | 2.199 |

| Development budget | Claim–citation precision, answerable | Citation completeness, answerable | Unanswerable positions with unsupported claims / 40 |
| --- | ---: | ---: | ---: |
| Baseline 5 / 3,000 | 187/285 | 158/160 | 2 |
| 10 / 3,000 | 204/310 | 172/174 | 1 |
| 10 / 6,000 | 216/334 | 183/187 | 0 |

GraphRAG's complete evidence increased from 9/16 to 11/16 and 13/16. Its grounded count increased from 9/16 to 11/16 and 12/16, including small-corpus results of 5/8, 6/8 and 7/8 and large-corpus results of 4/8, 5/8 and 5/8. This is observed answer improvement at wider reader budgets on the development sample under matched rankings. At 10/6,000, correct abstentions fell from 7/8 at baseline to 5/8, and invalid outputs increased from one to two out of 24. These observations describe the development panel.

The 10/3,000 budget gained five grounded answers across two questions. The 10/6,000 budget gained seven across four questions and lost one correct abstention overall. Both stayed within the shared cost, latency and citation limits, but neither reached the required eight net grounded gains. GraphRAG at 10/6,000 was the only method-level alternative to gain three grounded answers. The accompanying loss of two correct abstentions and one additional invalid response failed the method-level reliability criteria. No alternative qualified for independent confirmation. The lab retained five passages and 3,000 evidence tokens.

## What do the methods cost?

![Hybrid had the lowest modeled query spend under observed caching. Agentic Hybrid cost the most per schedule, GraphRAG had the highest median latency and its index cost the most to build.](../figures/resource-tradeoffs.svg)

Costs are modeled in USD at the frozen historical Standard rate card, with input counts metered as requests. Observed pricing charges ordinary input, cache reads and timed cache writes by category. The ordinary-input sensitivity charges recorded language-model input as ordinary input while holding the same operations, token counts, and outputs. Native end-to-end timings include connection, receipt checks, retrieval and packing, reader calls, local validation and cleanup. They exclude separate schedule preflight and postflight. Nearest-rank p95 and median cover 48 held-out attempts per method.

| Method | Requests | Inference tokens | Observed USD | Ordinary-input USD | Observed / ordinary USD per grounded success | Native median / p95 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector | 144 | 108,728 | 0.015235990 | 0.01266944 | 0.00044075 / 0.00036686 | 1.474 / 2.218 |
| Hybrid | 144 | 117,664 | 0.010654675 | 0.01384584 | 0.00023443 / 0.00034416 | 1.482 / 2.311 |
| Contextual | 144 | 114,770 | 0.016175365 | 0.01347004 | 0.00039455 / 0.00032937 | 1.455 / 2.652 |
| GraphRAG | 336 | 149,956 | 0.020174525 | 0.01746160 | 0.00062709 / 0.00054344 | 3.688 / 4.854 |
| Agentic Hybrid | 252 | 231,192 | 0.163442595 | 0.13678980 | 0.00382749 / 0.00321139 | 2.819 / 4.356 |

Cost per grounded success includes spending on all 36 answerable attempts, including unsuccessful ones. Query totals include all 48 attempts. The held-out run used 1,020 requests and 722,310 inference tokens for USD 0.225683150 observed and USD 0.19423672 ordinary-input modeled spend. Hybrid recorded 51,856 cache-read tokens. Vector and Contextual recorded none. Vector and Contextual were below Hybrid in the ordinary-input scenario, with Contextual the lowest ordinary-input cost per grounded success. GraphRAG and Agentic Hybrid stayed more expensive than Hybrid under both treatments. The Terra assessments alone accounted for USD 0.151372750 (92.6%) of Agentic Hybrid’s observed cost.

| Held-out timing by operation, median / p95 in seconds | Retrieval and selection | Reader input count | Reader generation | Unallocated trace time |
| --- | ---: | ---: | ---: | ---: |
| Vector | 0.224 / 0.481 | 0.174 / 0.303 | 0.941 / 1.725 | 0.095 / 0.137 |
| Hybrid | 0.258 / 0.472 | 0.165 / 0.207 | 0.929 / 1.856 | 0.106 / 0.139 |
| Contextual | 0.272 / 0.311 | 0.172 / 0.248 | 0.896 / 2.023 | 0.115 / 0.169 |
| GraphRAG | 1.758 / 2.514 | 0.172 / 0.246 | 0.894 / 1.552 | 0.828 / 1.213 |
| Agentic Hybrid | 1.552 / 2.727 | 0.174 / 0.247 | 0.961 / 1.546 | 0.117 / 0.143 |

GraphRAG's retrieval and selection include native graph session work, mapping and packing. Agentic Hybrid's retrieval also includes assessment and any second round. Unallocated time is calculated per attempt and includes connection, receipt checks and other work. The timers do not isolate the inventory scan.

| Successful index builds aggregated across the two sizes | Requests | Inference tokens | Native seconds | Observed USD | Ordinary-input USD | Nominal vector bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared original for Vector, Hybrid and Agentic Hybrid | 424 | 145,345 | 86.080 | 0.002906900 | 0.00290690 | 2,605,056 |
| Contextual | 1,272 | 663,310 | 553.931 | 0.066099405 | 0.06268092 | 2,605,056 |
| GraphRAG | 11,717 | 2,290,408 | 4,970.438 | 0.317258715 | 0.36445064 | 33,779,712 |
| **Total** | **13,413** | **3,099,063** | **5,610.449** | **0.386265020** | **0.43003846** | **38,989,824** |

Six successful builds supplied the held-out evaluation and the development trial. Original and contextual indexes went from 100 to 324 vectors per build, with repeated enrichment for shared text across sizes in the contextual design. The GraphRAG build went from approximately 999 to 3,971 seconds in the two retained builds. Each build embeds chunks, entities and relations. GraphRAG incurred about 82% of observed construction charges. Nominal vector bytes use a float32 component calculation and exclude table, text, graph, index, cache and physical disk overhead. Query and construction costs are separate and are unamortised. The earlier interrupted small Graph build separately recorded USD 0.059180710 known modeled spend with one unresolved request. Exploratory parameter selection and failed validation query work added USD 0.138481390 separately. These construction and scale measurements cover two nested corpora on one setup.

The development trial used 994 requests and 1,300,144 inference tokens for USD 0.228719255 modeled observed spend, or USD 0.20405184 at ordinary input. Its ranking work was paid once per block. A single-budget scenario assigns the same shared-ranking cost to each hypothetical budget. Relative to baseline, 10/3,000 and 10/6,000 used 1.095× and 1.262× ordinary-input end-to-end spend and 1.061× and 1.108× reader p95. These are within-trial ratios. The held-out latency includes retrieval and local overhead. The development reader time starts after ranking.

## Limitations and conclusions

The held-out evaluation has 18 distinct answerable questions and six unanswerable questions. The development trial has eight and four. The two corpora are nested and synthetic. Writing style differs between authored and template-generated reports. A single execution per condition leaves order, cache, serving and reader variation unresolved. The depth search tried one alternative and the retained defaults failed mechanical validation. There was no independent confirmatory reader-budget experiment.

Both answer comparisons relied on AI-only semantic adjudication. Reviewers can share systematic errors, and disagreements over claim attachment and citation support matter when an answer hinges on entity scope or a required link. Cache history, chosen model roles, measured local overhead and modeled prices all affect resource comparisons. Nominal vector payload is only one part of storage.

Hybrid is a practical reference for similar workloads. It delivered complete evidence in 34/36 cases, shared the Vector index and had the lowest query spend under observed caching. Its 6/12 correct abstentions still warrant separate testing. Contextual and Agentic Hybrid each grounded one more held-out answer than Hybrid, but the paired comparisons leave the size and direction of any broader difference unresolved. A nonsignificant result does not establish equivalence. GraphRAG verified the source of every returned candidate in the held-out comparison, but its ordering and the common packer kept more required evidence from the reader. Wider budgets recovered some of that evidence. The development trial also exposed the accompanying trade-off in abstention and validity. The results support examining ranking, packing and reader behavior separately when diagnosing a RAG system.
