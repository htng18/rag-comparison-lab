# RAG Comparison Lab

## Motivation

When does a more complex retrieval-augmented generation (RAG) system justify its extra cost? We compared five ways to find evidence for the same answer model, or *reader*. We asked where evidence was lost as the collection grew and whether giving the reader more passages helped.

The results come from **Station Returns**, a 24-question study on synthetic reports. [Try the offline demo](#install-and-run-the-offline-demo) or run all five methods on [Orchard Relay](doc/BENCHMARKS.md), the separate six-question benchmark included here.

![Five retrieval paths feed original passages into one evidence packer and a shared reader that answers with citations or abstains.](figures/architecture.svg)

The study used GPT-6 Luna for reading, contextual prefixes and GraphRAG language tasks, GPT-6.1 Terra for agent assessment and `text-embedding-3-small` for embeddings. All five methods shared a limit of five passages and 3,000 evidence tokens.

## What the comparison found

At each corpus size, every method faced the same 18 answerable and six unanswerable questions. Total modeled query spend and median end-to-end latency cover **all 48 scheduled attempts per method** and exclude index construction.

| Method | Grounded answers | Correct abstentions | Median latency | Total query spend (USD) |
| --- | ---: | ---: | ---: | ---: |
| Vector | 26/36 | 5/12 | 1.474 s | 0.015236 |
| Hybrid | 30/36 | 6/12 | 1.482 s | 0.010655 |
| Contextual | 31/36 | 8/12 | 1.455 s | 0.016175 |
| GraphRAG | 24/36 | 5/12 | 3.688 s | 0.020175 |
| Agentic Hybrid | 31/36 | 7/12 | 2.819 s | 0.163443 |

A [grounded answer](doc/EVALUATION_METRICS.md) had to be valid, correct and complete, with cited support for every material claim.

**Hybrid is a useful reference for this workload.** It reused Vector’s index, delivered complete evidence in 34/36 cases and had the lowest modeled query cost under observed caching. Agentic Hybrid grounded one more answer at **15.3× the query cost**. Repricing the same language-model input at ordinary rates made Vector and Contextual cheaper than Hybrid.

None of the five prespecified comparisons of grounded answers reached statistical significance after Holm adjustment. The defaults failed a separate validation check. Each condition ran once. Two blinded AI reviews with reconciliation supplied the grades and could share errors. [Study design and limitations](doc/METHODOLOGY.md)

## Does corpus size matter?

The five methods produced **78/90** grounded answers on 64 reports and **64/90** on the same reports plus 112 distractors. The reader received all required evidence in 84/90 and 72/90 attempts, respectively. Each total covers the same 18 answerable questions across five methods.

![Grounded answers out of 18 on 64 versus 176 reports. Vector fell from 14 to 12, Hybrid 17 to 13, Contextual 16 to 15, GraphRAG 14 to 10 and Agentic Hybrid 17 to 14. All five descriptive intervals for paired method differences include zero.](figures/held-out.svg)

*Paired comparisons — A Vector · B Hybrid · C Contextual · D GraphRAG · E Agentic Hybrid*

Contextual had the smallest decline (16/18 to 15/18) and the highest count on the larger corpus. We ran the larger corpus first. With only two nested collections, we cannot separate size from run order or predict production scaling.

## Engineering lessons

**Inspect passage selection before changing retrievers.** In 19 of 38 failures on answerable questions, passage selection dropped evidence the ranking contained. Five rankings lacked evidence. In the other 14 failures the reader had all required evidence, yet nine answers confused entities or scope.

![Of 38 failures, 5 involved incomplete rankings, 19 involved evidence lost during packing and 14 occurred after complete evidence delivery.](figures/evidence-failures.svg)

**Check abstention and citation support separately.** Across methods, only 31/60 attempts on unanswerable questions ended in a correct abstention. Even a valid citation ID can point to a passage that fails to support the claim.

**Check grounding and abstention together when widening budgets.** In a replay of saved GraphRAG rankings, raising the token limit alone at five passages changed nothing. Ten passages and 6,000 tokens increased complete contexts from 25/36 to 31/36. The replay generated no answers. In a separate exploratory trial, the same change yielded more grounded GraphRAG answers (9/16 to 12/16) but fewer correct abstentions (7/8 to 5/8). [Budget and cost comparisons](doc/RESULTS_AND_FINDINGS.md#does-a-larger-evidence-budget-help)

## How to choose a RAG method

Test these choices on your own workload. Add complexity only when measured gains justify indexing costs, latency and query spend while meeting your reliability requirements.

| Method | When to try it |
| --- | --- |
| Vector | Start here to measure how well semantic similarity finds relevant passages. |
| Hybrid | Vector search misses exact identifiers or technical terms. |
| Contextual | Passages lose their meaning without the parent document’s context. |
| GraphRAG | Questions depend on relationships across documents. Check whether the supporting passages reach the reader. |
| Agentic Hybrid | An initial search exposes a specific gap that a follow-up query could fill. |

## Install and run the offline demo

From the repository root, use [uv and Python 3.13.11](doc/REPRODUCIBILITY_GUIDE.md#install-the-environment). Installation may download packages. The demo and tests then run without network access, a database or provider credentials.

```bash
uv sync --locked --python 3.13.11 --group dev
uv run --offline --no-sync python -B offline_guard.py demo
uv run --offline --no-sync python -B offline_guard.py test
```

The two-question demo uses simulated provider and storage responses. Live runs can send questions and documents to the provider and incur charges. See the [blank environment example](.env.example) and [PostgreSQL configuration](compose.yaml).

## Verify the published data

From the same directory, use Python 3 to check the published [aggregate data](publication-aggregates.json). The checksum command verifies the release files.

```bash
python3 -B publication_data.py verify
sha256sum --strict --check --quiet SHA256SUMS
```

The [reproducibility guide](doc/REPRODUCIBILITY_GUIDE.md) explains how to regenerate summary tables and charts and run Orchard Relay. The original held-out questions and judgments remain in evaluator custody.

## Documentation

- [Introduction to the five RAG techniques](doc/RAG_METHODS_INTRODUCTION.md)
- [Software architecture and provenance](doc/ARCHITECTURE.md)
- [Research methodology](doc/METHODOLOGY.md)
- [Evaluation metrics and worked example](doc/EVALUATION_METRICS.md)
- [Comparative results, reader-budget sensitivity and resource costs](doc/RESULTS_AND_FINDINGS.md)
- [Public release inventory](doc/PUBLICATION_INVENTORY.md)

## AI assistance and data provenance

HT, the project owner, directed the research, approved the methodological decisions and takes responsibility for the findings. OpenAI’s ChatGPT assisted with research planning, experimental design, interpretation and documentation. Codex assisted with software implementation, synthetic corpus generation, testing, refactoring and technical review.

Both [Station Returns](doc/BENCHMARKS.md#interpret-the-original-comparison) and [Orchard Relay](benchmark/DATA_CARD.md) are synthetic datasets created for this project with Codex assistance. Their organisations, events and operational records are fictional. Station Returns supplied the research data. Orchard Relay is a separate demonstration.

In the held-out comparison, two AI reviewers independently assessed answers with method labels hidden. Their judgments were reconciled before unblinding. In the separate reader-budget trial, a third AI reviewer independently reconciled the two blinded reviews. Neither study used human adjudication. AI reviewers can share errors even when they agree. See the [scoring methodology](doc/METHODOLOGY.md#how-are-answers-and-evidence-scored).

Use of these tools implies no endorsement, sponsorship or independent validation by OpenAI.

## Licence and scope

The [MIT licence](LICENSE) covers original lab code, tests, examples, documentation, figures, configurations, original expression in the aggregates and tables, and the Orchard Relay reports, manifests, questions and reference annotations. Preserve the copyright and permission notice in copies or substantial portions.

Station Returns has a separate corpus-only MIT notice preserving earlier rights. Research questions, gold annotations and private records remain outside both packages. Facts, public-domain material and [third-party works, models, trademarks and services](THIRD_PARTY_NOTICES.md) fall outside the lab grant.
