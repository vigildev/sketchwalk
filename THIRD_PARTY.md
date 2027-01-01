# Third-party material

The MIT licence in `LICENSE` covers the code in this repository. It does not cover these:

| What | From | Licence |
|---|---|---|
| `docs/data/model.bin.gz` | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), rounded to 8 bits and repacked | Apache 2.0 |
| `docs/data/text/`, `docs/data/titles.txt.gz` | [Simple English Wikipedia](https://simple.wikipedia.org) and its contributors, shortened | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `docs/data/sketches.bin.gz`, `sharpen-*.bin.gz`, `map.bin.gz` | Computed from that text with that model | CC BY-SA 4.0 |
| `bench/rivals/symphonyqg_no_avx512.patch` | Quotes a few lines of [RaBitQ-Library](https://github.com/VectorDB-NTU/RaBitQ-Library) | Apache 2.0 |

The full Apache 2.0 text is in `docs/licences.txt`. The benchmark datasets are downloaded, not included.
