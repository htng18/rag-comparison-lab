# Five approaches to retrieval-augmented generation

A language model can explain a policy in fluent prose and still quote the wrong edition. Retrieval-augmented generation (RAG) gives the model a chance to find the relevant edition and answer from the text. This guide follows the same question through five ways of finding that evidence, using the RAG Comparison Lab to show what each approach requires in practice.

## 1. From documents to grounded answers

A standalone large language model (LLM) answers from its learned parameters and the text supplied in the request. Its training may predate a document, and private material may never have been available to it. Even if it recalls a fact correctly, it may be unable to identify the source or distinguish versions. RAG makes a selected collection searchable and brings relevant excerpts into the request at answer time. Updating that collection can make new information available without retraining the model. The original RAG research combined a learned generator with a dense retrieval index. In application pipelines such as this lab, retrieval and the answer reader are separate components. [Lewis et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)

1. **Document ingestion** parses the source files and records where their text came from.
2. **Chunking** splits the text into searchable passages. Overlap can help preserve information across boundaries, though it can also produce redundant candidates.
3. **Embedding and indexing** convert passages into vectors for semantic search and store them alongside their source identifiers. Other methods may add term statistics or a graph.
4. **Retrieval** searches the prepared collection for a question and returns ranked candidates.
5. **Evidence selection** chooses which candidates reach the answer reader. Whole passages compete for a limited number of slots and a limited number of tokens. A passage can be retrieved successfully and still be left out.
6. **Answer generation** gives the original question and selected evidence to the reader. The lab asks it to cite supporting passages or abstain when the evidence is insufficient. Local validation checks the response format and which citation IDs were supplied. Checking that a cited passage actually supports a claim is a separate task.

```mermaid
flowchart TB
    accTitle: Conventional retrieval-augmented generation
    accDescr: Indexing turns documents into passages and vectors. At query time ranked candidates are packed and sent with the question to an answer reader.
    subgraph build["Indexing"]
        Docs["Approved documents"] --> Parse["Parse and chunk"]
        Parse --> Originals["Original passages and source IDs"]
        Parse --> Embed["Passage embedding model"]
        Embed --> Index["Vector store"]
    end
    subgraph query["Query time"]
        Question["Question"] --> QueryEmbed["Query embedding model"]
        QueryEmbed --> Retrieve["Similarity search"]
        Retrieve --> Select["Select evidence"]
        Select --> Reader["Answer reader LLM"]
        Question --> Reader
        Reader --> Response["Cited answer or abstention"]
    end
    Index --> Retrieve
    Originals --> Select
```

**Retrieval quality** concerns how high the supporting evidence appears and whether the necessary pieces reach the reader. **Grounded answer quality** concerns whether the answer is correct, complete and supported by the evidence actually supplied. A high-ranked passage can address the right topic while omitting the decisive detail. Even with every necessary passage, a reader can join the wrong records, make an unsupported inference, or abstain. These distinctions help locate failures in the ranking, evidence selection or reader.

### One fictional collection for all five methods

Imagine an exhibit with two visually similar lenses. Each row shows an original passage and enough of its parent document to explain the example. The passages are newly written for this guide.

| Passage | Parent document | Original passage |
| --- | --- | --- |
| P1 | Exhibit asset register | “Lens PX-17 is housed in the Lantern Room. See the room's service bulletin for the inspection schedule.” |
| P2 | Lantern Room service bulletin for exhibit lenses | “The Lantern Room's next scheduled inspection is on 14 May 2031.” |
| P3 | Atrium Room equipment notice | “Lens PX-71 is in the Atrium Room. Its next inspection is on 8 May 2031.” |

**Question.** Which room houses lens PX-17, and on what date is that room's next inspection?

**Supported answer.** PX-17 is housed in the Lantern Room (P1). The room's bulletin gives 14 May 2031 (P2).

The examples below imagine two evidence slots so that ranking differences are visible. They illustrate possible behaviour and use no measured scores or benchmark cases. With three short passages, several methods may readily retrieve every passage at the lab's actual default of five passage slots and 3,000 evidence tokens.

## 2. Vector RAG

### Concept and motivation

Vector RAG searches for passages whose meaning is close to the question in a learned representation. It is the conventional baseline here. It can retrieve a passage about a scheduled examination for a query about an upcoming inspection, even when the wording differs. [Karpukhin et al., 2020](https://aclanthology.org/2020.emnlp-main.550/)

### Technical principles

An embedding model maps text to a vector of numbers. An embedding of the question is compared with passage embeddings in the same space. One common measure is **cosine similarity**, which compares the directions of two nonzero vectors.

```math
\operatorname{cos}(q,p)=\frac{q\cdot p}{\lVert q\rVert_2\,\lVert p\rVert_2}
```

Here $q$ and $p$ are the question and passage vectors. Larger values indicate closer alignment. Cosine distance is $1-\operatorname{cos}(q,p)$, so ascending distance gives the same ordering as descending similarity. Similarity measures closeness in the embedding space. It does not verify that a passage answers the question. [pgvector operator documentation](https://github.com/pgvector/pgvector#querying)

### Architecture and processing workflow

**Indexing.** Embed each original passage and store its vector with a reference to the source span.

**Query time.** Embed the question, rank the stored vectors by distance, resolve the hits to original passages and pack those passages for the reader.

```mermaid
flowchart TB
    accTitle: Vector RAG architecture
    accDescr: Passage vectors are stored at indexing time. At query time the question vector ranks originals, which are packed for the shared reader.
    subgraph build["Indexing"]
        Docs["Documents"] --> Originals["Original passages"]
        Originals --> Embed["Passage embedding model"]
        Embed --> Index["Original vector store"]
    end
    subgraph query["Query time"]
        Question["Question"] --> QE["Query embedding model"]
        QE --> Dense["Exact cosine search"]
        Dense --> Pack["Pack original evidence"]
        Pack --> Reader["Shared answer reader LLM"]
        Question --> Reader
        Reader --> Answer["Cited answer or abstention"]
    end
    Index --> Dense
    Originals --> Pack
```

### Illustrative example

The vector search may find P1 because it discusses the location of a lens. It may also rank P3 above P2. P3 closely resembles the whole question, while P2 discusses the Lantern Room's schedule without mentioning the lens. If the two slots go to P1 and P3, the reader can identify the Lantern Room but should not use the Atrium Room's date.

### Implementation in the RAG Comparison Lab

`documents.py` parses and chunks the originals, with 500-token windows and 64-token overlap for the reported dense layouts. `vector.py` fixes the embedding model to `text-embedding-3-small` at 1,536 dimensions. `database.py` uses PostgreSQL 16 with pgvector through asyncpg, orders exact cosine distance with `<=>` and breaks ties by passage ID. The default candidate depth is 30. There is no approximate-nearest-neighbour index in this path. Vector, Hybrid and Agentic Hybrid use the same original vector store. [OpenAI embedding documentation](https://developers.openai.com/api/docs/guides/embeddings)

### Advantages and limitations

Vector RAG is a reasonable starting point for paraphrased questions against manuals, policies and document collections. Its build requires passage embeddings and vector storage. Queries require a question embedding, a search and a reader call. Exact distance comparisons become more work as the collection grows. Embeddings may blur distinctions among similar identifiers, dates or versions. Approximate search is an option in larger systems, with its own speed and recall trade-off.

## 3. Hybrid RAG

### Concept and motivation

Hybrid RAG combines semantic search with term-based search. The lexical ranking can surface a rare asset code or exact technical term that the vector search ranks weakly. The vector ranking can still retrieve relevant paraphrases that share few terms with the question.

### Technical principles

**BM25** scores term matches using term frequency, term rarity and a document-length adjustment. In this lab the unit being scored is a passage. One standard form of the BM25 score is below. [Robertson and Zaragoza, 2009](https://doi.org/10.1561/1500000019)

```math
\operatorname{BM25}(Q,d)=
\sum_{t\in Q}\operatorname{IDF}(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\left(1-b+b\frac{|d|}{\operatorname{avgdl}}\right)}
```

$Q$ is the query, $d$ is the passage, $f(t,d)$ counts term $t$ in the passage, and $|d|$ and $\operatorname{avgdl}$ are the passage's token count and the mean passage length under lexical tokenization. The inverse document frequency, $\operatorname{IDF}$, controls the weight of common and rare terms. $k_1$ controls how quickly repeated mentions stop helping, and $b$ controls length normalization. Libraries can vary in how they calculate IDF and handle common terms.

**Reciprocal rank fusion (RRF)** combines positions from the input rankings. This makes cosine distances and BM25 scores usable together without calibrating them to one scale. With the lab's truncated rankings, a passage contributes only in the lists where it appears. Rank starts at 1. The constant $k$ controls how quickly the contribution drops with rank. [Cormack, Clarke and Büttcher, 2009](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)

```math
\operatorname{RRF}(d)=
\sum_{r:\,d\in r}\frac{1}{k+\operatorname{rank}_r(d)}
```

For instance, with $k=60$, ranks 1 and 3 contribute $1/61+1/63$, about 0.03227. A single first-place appearance contributes about 0.01639. Agreement can be valuable even when neither list gives a passage the top position.

### Architecture and processing workflow

**Indexing.** Reuse the original vector store and preserve the original text for lexical search. Other Hybrid systems may precompute an inverted index for their lexical channel.

**Query time.** Search once by embedding similarity and once by BM25, fuse the two rankings, then pack original passages for the shared reader.

```mermaid
flowchart TB
    accTitle: Hybrid RAG architecture
    accDescr: Original passage text feeds BM25 and passage vectors feed cosine search. Reciprocal rank fusion merges their rankings before the shared reader.
    subgraph build["Indexing"]
        Docs["Documents"] --> Originals["Original passages"]
        Originals --> Embed["Passage embedding model"]
        Embed --> Index["Original vector store"]
    end
    subgraph query["Query time"]
        Question["Question"] --> QE["Query embedding model"]
        Question --> Lexical["BM25 over original text"]
        QE --> Dense["Exact cosine search"]
        Dense --> Fuse["Reciprocal rank fusion"]
        Lexical --> Fuse
        Fuse --> Pack["Pack original evidence"]
        Pack --> Reader["Shared answer reader LLM"]
        Question --> Reader
        Reader --> Answer["Cited answer or abstention"]
    end
    Index --> Dense
    Originals --> Lexical
```

### Illustrative example

The lexical search can reward the exact identifier PX-17 in P1. Strong lexical placement may lift the register to the top of the fused list. P3 also shares terms such as “lens” and “inspection,” and P2 still lacks the exact identifier and the term “lens” in its passage text. Hybrid retrieval can help resolve which lens the question refers to while leaving the correct inspection date outside the two slots.

### Implementation in the RAG Comparison Lab

`hybrid.py` builds `rank-bm25` 0.2.2's in-memory `BM25Okapi` scorer at query time. Case-folding and a Unicode tokenizer preserve compound terms such as `PX-17`. Only passages sharing at least one query token are eligible for the lexical ranking. The parameters are `k1=1.5`, `b=0.75` and `epsilon=0.25`, with the library's handling of negative IDF values. The lab takes up to 30 candidates from each list, applies RRF with `k=60`, counts each original span at most once per list and breaks fused score ties by passage ID. [rank-bm25 maintainer documentation](https://github.com/dorianbrown/rank_bm25)

### Advantages and limitations

Hybrid is useful when users alternate between natural-language questions and exact identifiers. This implementation requires no second vector index or additional LLM call, but local BM25 construction and scoring add CPU and memory work per query. Precomputed lexical postings are a common scaling option. Term overlap can also promote distracting versions of a record. Fusion can reorder candidates and cannot recover a passage absent from both input lists.

## 4. Contextual RAG

### Concept and motivation

A short passage may be hard to find once it is detached from its title, entity or time period. Contextual RAG adds a document-aware prefix to the searchable text of each passage. The lab applies it to both branches of Hybrid search so that a missing name can become a lexical match and the embedding can better represent what the passage describes. [Anthropic's contextual retrieval method](https://www.anthropic.com/research/contextual-retrieval)

### Technical principles

An enrichment LLM reads the source document and the selected chunk, then writes a short prefix locating that chunk in its parent. The retrievers search the prefix joined to the original passage. The prefix changes both the vector and the token statistics used for retrieval. Store the original span separately so that citations point to source text.

### Architecture and processing workflow

**Indexing.** Send the parent document and original chunk to the enrichment model. Cache the prefix and embed the enriched text in a distinct vector store.

**Query time.** Use cosine search over contextual embeddings and BM25 over the enriched text. Fuse the rankings and pack the associated original passages for the reader.

```mermaid
flowchart TB
    accTitle: Contextual RAG architecture
    accDescr: An enrichment LLM supplies a prefix for retrieval text. The two search branches rank originals, and the prefix stays out of reader evidence.
    subgraph build["Indexing"]
        Docs["Parent documents"] --> Originals["Original passages"]
        Docs --> Enrich["Contextual enrichment LLM"]
        Originals --> Enrich
        Enrich --> Prefix["Cached prefixes"]
        Prefix --> Text["Prefix plus passage"]
        Originals --> Text
        Text --> Embed["Passage embedding model"]
        Embed --> Index["Contextual vector store"]
    end
    subgraph query["Query time"]
        Question["Question"] --> QE["Query embedding model"]
        Question --> Lexical["BM25 over enriched text"]
        QE --> Dense["Exact cosine search"]
        Dense --> Fuse["Reciprocal rank fusion"]
        Lexical --> Fuse
        Fuse --> Pack["Pack original evidence"]
        Pack --> Reader["Shared answer reader LLM"]
        Question --> Reader
        Reader --> Answer["Cited answer or abstention"]
    end
    Text --> Lexical
    Index --> Dense
```

### Illustrative example

A prefix for P2 might read, “This is the Lantern Room's exhibit lens maintenance schedule.” That adds the term “lens” from the parent document and may strengthen P2 for both search branches. Both branches still use the original question, so the prefix can help P2 look more relevant without discovering the identity of PX-17. If P2 reaches the reader, its original sentence names the room and gives the date. The reader can combine that with P1.

### Implementation in the RAG Comparison Lab

`contextual.py` provides the parent document, section and original chunk to the enrichment prompt in `provider.py`. Generated prefixes are cached under source- and configuration-bound keys. The lab checks prefix validity and caps the prefix at 256 embedding tokens. It stores contextual embeddings under a distinct index identity and uses cached prefixes to construct BM25 inputs. `cli.py` routes the ranked originals through the same evidence packer and reader used by the other methods. The expanded evaluation profile used GPT-6 Luna for enrichment. No enrichment model call is needed per query against a ready contextual index.

### Advantages and limitations

Contextual enrichment can help with passages dominated by pronouns, short table entries or wording that depends on headings. It adds build-time LLM calls and input tokens, a prefix cache and separate embeddings. Prefixes also increase lexical scoring input. Longer parent documents can make enrichment expensive, and changes to source text or the configuration can require re-enrichment. Misleading prefixes may move the wrong passage up the ranking even when they are kept out of the reader's evidence.

## 5. GraphRAG

### Concept and motivation

GraphRAG is a family of methods that use a graph to help find related information. An entity match can point toward other documents through relationships as well as textual similarity. Microsoft GraphRAG, for example, uses graph community summaries for broad questions about a collection. The lab evaluates a LightRAG-based approach to evidence retrieval for a shared reader. [Edge et al., 2024](https://arxiv.org/abs/2404.16130) · [Guo et al., 2025](https://aclanthology.org/2025.findings-emnlp.568/)

### Technical principles

A **knowledge graph** represents entities as nodes and relationships among them as edges. An indexing model can extract entities and relationships from text, link them to source chunks and merge repeated mentions. LightRAG combines graph context with vector search. Its keyword stage can identify concrete entities and broader relationship concepts, while the vector channel can retrieve similar chunks directly. Extracted relationships may be incomplete or wrong. In this lab they are search aids, and original text is required to support the final answer.

### Architecture and processing workflow

**Indexing.** Chunk documents in the graph system, extract entities and relationships, and store graph records, vectors and their source associations.

**Query time.** LightRAG uses keyword extraction and graph/vector retrieval. The adapter maps returned chunks to original spans, then sends verified originals through the same selection and reader stages as the other methods.

```mermaid
flowchart TB
    accTitle: GraphRAG architecture
    accDescr: LightRAG builds graph and vector stores. Mix retrieval returns source chunks that must map to verified original text before reaching the shared reader.
    subgraph build["Indexing"]
        Docs["Documents"] --> Chunks["LightRAG source chunks"]
        Chunks --> Extract["Entity and relationship extraction LLM"]
        Extract --> Graph["Graph and source associations"]
        Extract --> VE["Embedding model"]
        Chunks --> VE
        VE --> Vectors["Graph and chunk vectors"]
    end
    subgraph query["Query time"]
        Question["Question"] --> Keywords["Keyword extraction LLM"]
        Question --> QE["Query embeddings"]
        Keywords --> Mix["LightRAG Mix retrieval"]
        QE --> Mix
        Mix --> Map["Verify and map returned source chunks"]
        Map --> Pack["Pack original evidence"]
        Pack --> Reader["Shared answer reader LLM"]
        Question --> Reader
        Reader --> Answer["Cited answer or abstention"]
    end
    Graph --> Mix
    Vectors --> Mix
    Docs --> Map
```

### Illustrative example

If the graph associates PX-17 with the Lantern Room and connects the Lantern Room to its inspection schedule, both P1 and P2 may become relevant retrieval candidates. P3 refers to a different lens and room. The two links illustrate how a graph can connect the facts. The answer still needs the original passages, even if the graph has correctly represented the relationship.

### Implementation in the RAG Comparison Lab

`graph.py` configures LightRAG 1.5.8 with isolated PostgreSQL-backed document, graph and vector storage and its own fixed-token chunk layout. At query time it calls `aquery_data` with `mode="mix"`, `top_k=30` and `chunk_top_k=30` by default, with reranking disabled. These are native search settings, separate from the final reader budget. `graph_provenance.py` maps LightRAG chunks back to original source text and offsets. The adapter checks provenance against the retained inventory for the reported evaluations and only forwards mapped original passages. The expanded profile used GPT-6 Luna for graph extraction, merge summaries and keyword generation. The final answer still comes from the shared reader. [LightRAG implementation documentation](https://github.com/HKUDS/LightRAG/blob/main/docs/LightRAG-API-Server.md)

### Advantages and limitations

Graph-based search can help when questions depend on recurring relationships across sources or on a chain of facts expressed in different terms. Building its index requires extraction, potential merge summaries, embeddings and additional graph, vector and provenance storage. Queries can add keyword inference, graph lookups and provenance checks. Entity aliases, wrongly merged records, incomplete edges and unmappable chunks can all make retrieval worse. A graph that organizes candidate evidence well still leaves synthesis and citation support to the reader.

## 6. Agentic Hybrid RAG

### Concept and motivation

The initial retrieval can reveal what the query should have asked. Agentic Hybrid RAG lets a model assess the first set of passages and request one more search for a specific gap. This is a bounded instance of model-guided tool use. The lab implements one assessment followed by at most one additional local retrieval. [Yao et al., 2023](https://arxiv.org/abs/2210.03629)

### Technical principles

The assessment LLM sees the question and a packed view of the first Hybrid ranking. It returns a structured sufficiency decision, the missing information where applicable and an optional search query. A valid follow-up triggers another round of the same Hybrid retriever. RRF combines the ranks of both rounds, then evidence is packed anew. The assessor is making a retrieval decision. Even a positive sufficiency judgment does not verify the answer that the reader will write.

### Architecture and processing workflow

**Indexing.** Reuse the original dense vector store and the original passages required by Hybrid search.

**Query time.** Run Hybrid search once and assess its packed evidence. If the assessor supplies a useful, valid and distinct follow-up, run Hybrid again and fuse the two round rankings. The original question and newly selected evidence then go to the shared reader.

```mermaid
flowchart TB
    accTitle: Agentic Hybrid RAG architecture
    accDescr: One assessment of the initial Hybrid ranking can trigger one additional local Hybrid search. The shared reader answers the original question after final evidence packing.
    subgraph build["Indexing"]
        Docs["Documents"] --> Originals["Original passages"]
        Originals --> Embed["Passage embedding model"]
        Embed --> Index["Original vector store"]
    end
    subgraph query["Query time"]
        Question["Question"] --> First["Hybrid round 1"]
        First --> AssessmentPack["Pack evidence for assessment"]
        AssessmentPack --> Assessor["Evidence assessment LLM"]
        Question --> Assessor
        Assessor --> Gate{"Valid follow-up query?"}
        Gate -->|Yes| Second["Hybrid round 2"]
        Second --> Fuse["Fuse round rankings"]
        First --> Fuse
        Gate -->|No| Keep["Use initial ranking"]
        First --> Keep
        Keep --> Pack["Pack original evidence"]
        Fuse --> Pack
        Pack --> Reader["Shared answer reader LLM"]
        Question --> Reader
        Reader --> Answer["Cited answer or abstention"]
    end
    Index --> First
    Index --> Second
    Originals --> First
    Originals --> Second
```

In each Hybrid round, the embedding model feeds exact cosine search and the original text feeds BM25. The two rankings are fused before the workflow uses the result.

### Illustrative example

Suppose P1 and P3 take the first two slots. P1 identifies the Lantern Room, while P3 gives a date for the wrong room. The assessor might request “Lantern Room service bulletin next scheduled inspection.” The second ranking may elevate P2 through its inspection wording and semantic match. The lexical branch can now match “Lantern Room” directly in P2's original date sentence. If P1 and P2 survive fusion and packing, the reader can answer both parts from their sources.

### Implementation in the RAG Comparison Lab

`agentic.py` uses LangGraph 1.3.6 `StateGraph` and a conditional edge to stop or run the follow-up. The expanded profile used GPT-6.1 Terra for the one assessment, separate from the GPT-6 Luna answer reader. The lab discards malformed, empty or unusable queries and queries equivalent to the first after normalization. It fuses one-based round ranks at depth 30 per round by default, using the shared RRF implementation. There is no external search or further assessment loop. [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

### Advantages and limitations

This approach suits questions where an initial result can identify the missing entity or narrow an ambiguous search. It reuses the Hybrid index, with an extra LLM assessment on the query path and a potential second embedding and search. Those sequential operations can add latency and cost. The assessor may stop too early, search for the wrong gap or amplify a distracting candidate. The final evidence limit still applies even if two rounds find more useful passages.

## 7. Comparing the five approaches

All five methods feed the same reader. To decide what to try next, compare what each method adds with the failure you want it to fix.

| Method | Extra work to measure | What to check on your questions |
| --- | --- | --- |
| Vector | Embed original passages, then embed the query and scan the index. | Do paraphrases match? Do similar identifiers get confused? |
| Hybrid | Reuse Vector’s index. Build and score a BM25 ranking for each query, then fuse ranks. | Do exact terms lift the right record above similar versions? |
| Contextual | Generate and cache prefixes, then index and search enriched text. | Do isolated fragments become easier to find? Check whether a generated prefix misdirects search. |
| GraphRAG | Construct a graph and vector stores. Extract keywords and map retrieved chunks back to sources. | Do both ends of a relationship reach the reader within the evidence budget? |
| Agentic Hybrid | Assess the first result and optionally run and fuse a second search. | How often does the follow-up fill a missing link, and what does the extra latency buy? |

### Where to find the results

See the [software architecture](ARCHITECTURE.md) for the shared implementation and original-source provenance. The [research methodology](METHODOLOGY.md) defines the comparisons and the [results](RESULTS_AND_FINDINGS.md) cover the held-out evaluation, retrospective evidence replay and exploratory development trial.

## References

### Original research and method descriptions

- Lewis, Patrick, et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). *Advances in Neural Information Processing Systems*, 33.
- Karpukhin, Vladimir, et al. (2020). [Dense Passage Retrieval for Open-Domain Question Answering](https://aclanthology.org/2020.emnlp-main.550/). *EMNLP 2020*, pp. 6769–6781.
- Robertson, Stephen, and Hugo Zaragoza (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). *Foundations and Trends in Information Retrieval*. Author survey of BM25 and its foundations.
- Cormack, Gordon V., Charles L. A. Clarke and Stefan Büttcher (2009). [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf). *SIGIR 2009*, pp. 758–759.
- Anthropic (2024). [Introducing Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval). First-party engineering article, 19 September.
- Edge, Darren, et al. (2024). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130). arXiv preprint.
- Guo, Zirui, Lianghao Xia, Yanhua Yu, Tu Ao and Chao Huang (2025). [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://aclanthology.org/2025.findings-emnlp.568/). *Findings of EMNLP 2025*, pp. 10746–10761.
- Yao, Shunyu, et al. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). *ICLR 2023*. The link points to the authors' preprint, first posted in 2022.

### Official implementation documentation

- [pgvector query operators and indexing](https://github.com/pgvector/pgvector#querying).
- [OpenAI vector embeddings](https://developers.openai.com/api/docs/guides/embeddings).
- [rank-bm25 maintainer repository](https://github.com/dorianbrown/rank_bm25).
- [LightRAG retrieval API and modes](https://github.com/HKUDS/LightRAG/blob/main/docs/LightRAG-API-Server.md).
- [LangGraph Graph API and conditional edges](https://docs.langchain.com/oss/python/langgraph/graph-api).
