# Experimental limitations

The [findings](RESULTS_AND_FINDINGS.md) show where five RAG pipelines lost evidence on Station Returns. Their relative performance on other workloads remains uncertain.

## What the study investigated

| Check | What the evidence supports | Next study |
| --- | --- | --- |
| Synthetic corpora | We tested the larger of two nested collections first. Run order and repeated templates limit how well the decline in grounding predicts performance at scale. | Vary size across independent real-world collections and counterbalance run order. |
| [Parameter optimisation](METHODOLOGY.md#configuration-and-limits-of-optimisation) | Retrieval depths of 30 and 45 tied on eight exploration questions. The defaults failed a separate mechanical validation check. The best settings remain unknown. | Give each method a comparable tuning budget and validate settings before held-out testing. |
| [Evidence budgets](RESULTS_AND_FINDINGS.md#does-a-larger-evidence-budget-help) | Replay measured coverage only. In a separate 12-question development trial, the widest budget improved GraphRAG grounding but reduced correct abstentions. The study retained five passages and 3,000 evidence tokens without establishing an optimum. | Vary passage and token limits separately on fresh questions. Check grounding, abstention and validity together. |
| [Modeled costs](RESULTS_AND_FINDINGS.md#what-do-the-methods-cost) | Repricing the same usage at ordinary input rates changed the cost ranking. Both estimates use historical prices and cannot predict a deployment bill. | Compare actual charges with cold and warm caches. Spread index costs over realistic query volumes. |

## What remains open

**Would another reader change the comparison?** Using GPT-6 Luna as the common reader controlled one source of variation across the five methods. GPT-6.1 Terra assessed evidence for Agentic Hybrid. [Earlier Terra controls](METHODOLOGY.md#configuration-and-limits-of-optimisation) used different documents and questions, leaving reader sensitivity unresolved.

Terra or another reader could interpret competing passages differently, changing answer quality, abstention behaviour and relative method performance in either direction. To isolate that effect, give each reader the same saved evidence for each method and repeat generation with fixed instructions and budgets.

| Limitation | Implication | Next study |
| --- | --- | --- |
| Embeddings | Only `text-embedding-3-small` was used. Another embedding model could reorder passages. | Rebuild indexes with alternative embeddings, holding passages, queries and search settings fixed. |
| [Implementations](ARCHITECTURE.md) | GraphRAG used LightRAG Mix. Agentic Hybrid allowed one follow-up. Results apply to these specific designs. | Compare several implementations per architecture under matched resource limits. |
| [Sample size](METHODOLOGY.md#paired-analysis) | Both sizes reused the same 18 answerable and six unanswerable held-out questions. The paired tests established neither superiority nor equivalence. | Sample more independent questions, especially unanswerable ones, targeting a meaningful effect size. |
| Stochastic generation | Each condition ran once. Some identical reader inputs produced different answers, so small differences may reflect sampling variation. | Repeat conditions in random order and measure variation within each question. |
| [AI-only adjudication](METHODOLOGY.md#how-are-answers-and-evidence-scored) | Blinded AI reviewers can share errors. The uncertainty estimates treat reconciled judgments as fixed. | Ask blinded human reviewers to audit answers and citations, including cases where AI reviewers agreed. |
| [Reproducibility](REPRODUCIBILITY_GUIDE.md) | Public summaries regenerate tables and figures. Full reconstruction requires evaluator-held inputs and judgments. Orchard Relay is a separate demonstration. | Design a benchmark with shareable questions, evidence, versioned settings, outputs and review records. |
