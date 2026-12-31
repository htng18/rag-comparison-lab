# Which benchmark should I use?

Use **Orchard Relay** to run all five methods and inspect their answers. Use the **Station Returns** summaries to interpret the original research results. Each collection has its own documents and question set.

| | Orchard Relay demonstration | Station Returns research comparison |
| --- | --- | --- |
| Reports in the small and large layouts | 5 and 9 | 64 and 176 |
| Distinct questions | 6 | 24 |
| Answerable and unanswerable | 4 and 2 | 18 and 6 |
| Scheduled responses across five methods and two sizes | 60 | 240 |
| Answerable and unanswerable observations per method | 8 and 4 | 36 and 12 |
| Included in this repository | Reports, questions, reference annotations and live workflow | Aggregate data, analysis, tables and figures |
| What you can do today | Run a fresh demonstration and review answers and citations | Check aggregate calculations and regenerate the published summaries |

## Run the demonstration

Follow the [Orchard Relay workflow](REPRODUCIBILITY_GUIDE.md). Its [configuration](../benchmark/config.json) binds two corpus manifests, [six questions](../benchmark/questions.json) and their [reference annotations](../benchmark/references.json). These fictional reports and annotations were created for this project with Codex assistance. Each report fits in one passage. At the default five-passage limit, a method can supply the entire small collection. The public questions and visible answers make this a workflow demonstration with little scope for generalising about retrieval quality.

The default report shows evidence availability, usage, timing and abstention. Reviewing the answers enables additional quality metrics. The two-question offline software demo uses fixed responses and is a separate check.

## Interpret the original comparison

The [research results](RESULTS_AND_FINDINGS.md) use the same 24 questions at both sizes. Each method therefore has 36 answerable observations from 18 distinct questions. The study used blinded AI reviews with reconciliation. The [methodology](METHODOLOGY.md) and [metrics guide](EVALUATION_METRICS.md) explain the design, denominators and uncertainty.

The separate **Station Returns corpus-only package** preserves the original reports and manifests. The lab archive contains only research summaries and figures for that study. The 64 small-layout reports also appear in the large layout, where 112 additional reports introduce competing material.

With those documents, readers can check source identity and rebuild indexes. Rerunning the original comparison would also require the held-out questions, scoring references, research execution settings and compatible review and scoring tools. The questions and gold evidence remain in evaluator custody. The Orchard Relay launcher and its quote-based references belong to the demonstration.

The [offline aggregate workflow](REPRODUCIBILITY_GUIDE.md#verify-and-render-offline) regenerates tables and figures from the retained summaries. Rechecking individual historical answers would require the original outputs, evidence and adjudication records. Even with access to the research inputs, fresh generations, rankings, judgments, costs and timings could differ.

The retrospective evidence replay reused saved rankings without generating answers. The separate live reader-budget trial used a 12-question development panel. Neither extends the 24-question held-out sample.
