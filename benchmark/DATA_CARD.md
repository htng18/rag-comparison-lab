# Orchard Relay data card

## AI assistance and data provenance

HT created Orchard Relay with OpenAI Codex assistance for the RAG Comparison Lab demonstration. The English-language reports describe fictional stations, seed tray deliveries, transfers and dispatch instructions. The reports, questions and reference annotations are synthetic. They describe no real organisation or event.

## Contents

The [small layout](data/small/manifest.json) contains five reports. The [large layout](data/large/manifest.json) keeps those five unchanged and adds four related reports. Each manifest records the SHA-256 digest of each source file. The [configuration](config.json) identifies the benchmark as `orchard-relay-v1` and records the digests of both manifests, the [six questions](questions.json) and their [reference annotations](references.json).

Both layouts use the same four answerable questions and two questions that the reports cannot answer. Index only the source reports. The reference answers and evidence quotes are for evaluation.

## Interpretation and limits

The questions and references are visible, and all five small-layout reports fit within the default passage limit. Use this collection to inspect retrieval, citations and abstention. It cannot establish performance on unseen questions or real operational records.

The default report leaves answer quality ungraded. The [optional worksheet](../doc/REPRODUCIBILITY_GUIDE.md#optional-answer-quality-scoring) supports human review of a fresh run. The [blinded AI judgments](../doc/METHODOLOGY.md#how-are-answers-and-evidence-scored) in the research findings concern Station Returns only.

The [lab’s MIT licence](../LICENSE) covers these materials. See the [project disclosure](../README.md#ai-assistance-and-data-provenance) for the roles of ChatGPT, Codex and the project owner.
