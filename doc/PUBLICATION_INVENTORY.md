# Public release inventory

The lab archive contains **89 files**, including [SHA256SUMS](../SHA256SUMS). From the extracted root, run `sha256sum --strict --check --quiet SHA256SUMS` to verify the other 88 files. This checks listed files only. Local installations and generated results add files.

| Location | Files | Contents |
| --- | ---: | --- |
| Root | 14 | README, MIT licence, third-party notices, configuration, utilities, aggregate data and checksum list |
| `benchmark/` | 25 | Orchard Relay [data card](../benchmark/DATA_CARD.md), reports, questions, references, configuration, comparison tools and supplementary table inputs |
| `src/` | 20 | Retrieval methods and shared application code |
| `tests/` | 11 | Offline tests and fixtures |
| `figures/` | 10 | One schematic and four research charts, each in SVG and PNG |
| `doc/` | 9 | Guides, [experimental limitations](LIMITATIONS.md) and this inventory |

[Station Returns](BENCHMARKS.md#interpret-the-original-comparison) is a separate corpus-only package. Its 248 files comprise 240 report placements, two manifests, five documentation and licensing files and a checksum list. The 64 shared documents are identical across layouts, giving 176 distinct reports. Neither archive includes the original evaluation questions, gold annotations, judgments or private runs.
