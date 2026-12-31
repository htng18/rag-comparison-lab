# Third-party notices and scope

The [MIT licence](LICENSE) covers the original lab materials identified in the [scope statement](README.md#licence-and-scope). Other rights holders retain their rights. This archive contains dependency declarations, lock metadata, image references and citations. It excludes the dependency distributions, container layers, font files, tokenizer vocabularies, model weights and third-party publications.

## Referenced software

The following upstream licence identifiers describe the versions used to prepare this edition. The [project configuration](pyproject.toml) declares the requirements and the [lockfile](uv.lock) records resolved Python distributions.

| Direct requirement | Version | Upstream licence |
| --- | --- | --- |
| asyncpg | 0.32.0 | Apache-2.0 |
| openai | 3.76.1 | Apache-2.0 |
| pgvector for Python | 0.5.1 | MIT |
| python-dotenv | 1.2.5 | BSD-3-Clause |
| pypdf | 7.4.2 | BSD-3-Clause |
| tiktoken | 0.14.0 | MIT |
| rank-bm25 | 0.2.2 | Apache-2.0 |
| lightrag-hku | 1.5.8 | MIT |
| langgraph | 1.3.6 | MIT |
| pydantic | 2.14.4 | MIT |
| pytest and Ruff, development only | 9.2.0 and 0.17.8 | MIT |
| setuptools, build requirement | 77 or newer, reviewed at 84.2.1 | MIT |

Installed dependencies retain their own terms. Preserve applicable copyright, licence, attribution and disclaimer notices, including required Apache notices and change statements, if redistributing any of those dependencies. Review the exact distributions, bundled components and transitive dependencies before doing so. See [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), [BSD-3-Clause](https://opensource.org/license/bsd-3-clause) and [MIT](https://opensource.org/license/mit).

The [database configuration](compose.yaml) refers to an external image. [PostgreSQL](https://www.postgresql.org/about/licence/) and the [pgvector server extension](https://github.com/pgvector/pgvector/blob/master/LICENSE) have their own notices. The Python client is listed separately above. The image, its operating system and any other installed components remain subject to their respective terms.

## Publications, rendered figures and services

The [methods introduction](doc/RAG_METHODS_INTRODUCTION.md) credits the referenced papers, software and technical documentation. The original diagrams and charts use rendered graphics and text. Retain the existing source credits and metadata. Matplotlib and DejaVu Sans are rendering resources. No font software or plotting library is bundled.

The lab uses public names to identify external projects and services. Their trademarks and hosted services remain outside the licence. API access, model use, tokenizer downloads and any external data processing are governed by the relevant provider agreements. The archive contains no service authorization, model weights or rights to third-party publications.
