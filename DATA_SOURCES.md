# Data sources and terms

- **LRE Relations factual files:** source files are fetched on demand from the authors’ [published factual-data directory](https://lre.baulab.info/data/factual/) by `harness/fetch_lre_data.py`. The script accepts only byte-for-byte SHA-256 matches to the frozen experiment manifest. The source page did not display a dataset license during this audit, so the source files are not redistributed in this repository.
- **UNESCO World Heritage snapshot:** `harness/unesco_world_heritage_2026-12-09.json` is the frozen input used by the run and next-cohort selector. UNESCO DataHub identifies the dataset as [CC BY-SA 4.0](https://data.unesco.org/explore/assets/whc001/export/). Attribution: UNESCO World Heritage List, [DataHub dataset `whc001`](https://data.unesco.org/explore/dataset/whc001/). The snapshot is retained with that source attribution and license.
- **Model activation captures:** the frozen safetensors captures are not redistributed. Supply the local cache from the earlier run with `--cache-dir`; they are required to validate the frozen fitting inputs and selected target rows.

The exact SHA-256 values for all repository files are listed in `SHA256SUMS`.
