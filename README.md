# Sketchwalk

A vector search engine in two C++ headers, plus a small Python wrapper. Give it millions of lists of numbers and it finds the ones closest to yours. That lookup sits behind AI search, recommendations and chatbots that read your documents.

On one CPU core, finding 95% of the true top 10, it was the fastest of seven engines tested on both datasets here: about **1.7 to 1.8 times as fast as SymphonyQG**, a leading research engine from SIGMOD 2025, over 3 times as fast as PAG (ICML 2026), Google's GINGER, Intel's SVS and PyNNDescent, and **4 to 5 times as fast as the best FAISS setup tested**.

The lead depends on the chip. Across eight other kinds of server chip, against SymphonyQG at its authors' own setting, the lead ran from 3.3x down to level on some ARM chips. And if you need 99.8% recall or more, use PAG. Details below.

**[Try it: Wikipedia by meaning](https://vigildev.github.io/sketchwalk/)**. All 224,482 Simple English Wikipedia articles, searched by meaning, inside a web page. No server.

![Chart](chart.png)

**Finding the top 10**

| Searches a second, one core | Recall | Sketchwalk | SymphonyQG | PAG | GINGER | Intel SVS | PyNNDescent | Best FAISS setup | FAISS HNSW |
|---|---|---|---|---|---|---|---|---|---|
| OpenAI embeddings, 226,772 x 1,536 | 95% | **34,298** | 20,617 (1.7x) | 10,472 (3.3x) | 9,389 (3.7x) | 9,161 (3.7x) | 7,986 (4.3x) | 6,460 (4.8x) | 2,349 (13.8x) |
|  | 99% | **8,408** | 5,554 (1.5x) | 4,869 (1.9x) | 3,360 (2.5x) | 2,919 (3.0x) | 2,991 (2.8x) | 3,044 (2.9x) | 832 (11.1x) |
| SIFT1M, 1,000,000 x 128 | 95% | **66,264** | 36,987 (1.8x) | 19,938 (3.4x) | 12,052 (5.6x) | 15,451 (4.3x) | 18,541 (3.6x) | 14,910 (3.9x) | 7,236 (8.1x) |
|  | 99% | **33,360** | 17,173 (1.9x) | 8,980 (3.8x) | 5,766 (5.8x) | 7,912 (4.2x) | 9,917 (3.3x) | 8,094 (4.8x) | 4,045 (9.6x) |

**Finding the top 100**

| Searches a second, one core | Recall | Sketchwalk | SymphonyQG | PAG | GINGER |
|---|---|---|---|---|---|
| OpenAI embeddings | 95% | **6,188** | 3,856 (1.65x) | 2,647 (2.4x) | 2,732 (2.3x) |
|  | 99% | **3,681** | 2,634 (1.4x) | 1,662 (2.2x) | 1,717 (2.1x) |
| SIFT1M | 95% | **11,928** | 7,302 (1.6x) | 4,531 (2.7x) | 2,990 (4.0x) |
|  | 99% | **9,028** | 4,600 (1.9x) | 3,309 (2.7x) | 2,345 (3.8x) |

Recall is the share of the true nearest that were found. In brackets: how many times faster Sketchwalk was, as the median of four or five side-by-side rounds. The two FAISS columns, and PyNNDescent on SIFT1M, were raced against Sketchwalk in separate sittings on the same machine, so go by their ratios.

**Finding nearly everything.** On the OpenAI embeddings the lead over PAG shrinks to 1.1x at 99.5% recall. At 99.8% PAG is 2.4 times as fast as Sketchwalk, and at 99.9% Sketchwalk did not get there with any setting tried, while PAG did.

## Use it

Needs Linux or macOS, Python 3 and a C++17 compiler. From this folder, ideally in a virtual environment:

```
python -m pip install numpy pybind11
sh build.sh
```

```python
import sketchwalk
index = sketchwalk.Index(vectors)                     # or metric="cosine"
ids, distances = index.search(questions, k=10)        # slack=0.02 is quicker, slack=0.2 is more thorough

index.add(more)                                       # returns the new ids
index.delete([3, 14, 15]); index.compact()
index.search(questions, filter=allowed)               # an array of ids, or one True or False per vector
index.save("my.index"); index = sketchwalk.Index.load("my.index")
```

It has hand-written inner loops for AVX-512, AVX-VNNI, AVX2 and ARM NEON, and plain C++ for everything else. Only Linux has been tested. To run the tests: `python -m pip install pytest`, then `python -m pytest tests`.

## How it works

1. **A graph.** Every vector links to 32 others. A search starts in the middle and keeps stepping to whichever vector looks closest.
2. **Each node carries its own map.** Beside its links, a node stores a tiny sketch of the step to each neighbour, 1 or 2 bits per direction. One visit to memory gives a distance guess for all 32 neighbours at once, with a few table lookups. The layout is from SymphonyQG, which built on NGT-QG from Yahoo Japan.
3. **Shorter sketches, corrected.** Real embeddings use some directions far more than others, so the sketch covers only the strongest 384 of 1,536. The missing directions are then corrected for: the true length of every step is known when the index is built, so each guess is scaled up to match it.
4. **One knob.** The search stops once its best remaining guess is more than `1 + slack` times the 10th result, in squared distance.
5. **A short list and a long list.** When many results are wanted, thousands of nodes wait to be visited, and rescanning them all took 40% of the time. Only the closest few hundred are now looked at on each step.
6. **No idle waiting.** Each thread keeps three searches in flight. While one waits for memory, another computes. A question on its own fetches its likely next step early instead.
7. **A second fast path for chips without AVX-512.** They lack the instructions the first one leans on. So the query is kept as two 4-bit halves and the projection in 4 bits, which lets sums run eight steps in 16 bits, and a small table stands in for the missing instruction that packs chosen values together.

Step 3 builds on known ideas. [FINGER](https://arxiv.org/pdf/2206.11408) (2022) estimates each step from its strongest directions alone, then uses the true lengths of the steps. [GINGER](https://arxiv.org/pdf/2611.08306) (2026) scores a shortened code and rescales it by the vector's full length. [MRQ](https://arxiv.org/pdf/2411.06158) bounds the missing part instead. What's particular to this engine is the combination with SymphonyQG's layout, and the speed it gives.

Switching only the correction off, and retuning, gives (OpenAI embeddings):

| Sketch covers | Recall | Gain from the correction |
|---|---|---|
| 384 directions (default) | 95% | 1.3x |
| 384 directions | 99% | 1.5x |
| 256 directions (first release, not rerun) | 95% | 1.7x |
| 256 directions (first release, not rerun) | 99% | 5.1x |

## How it was measured

- Intel Xeon at 2.3 GHz with AVX-512 and AMX, one search thread pinned to one core, 16 GB of memory, 1 January 2027. FAISS 1.16.1, rabitqlib 0.11.1 (the SymphonyQG authors' library), PAG at commit `e290b8d`, GINGER at `a340425`, scalable-vs 0.6.0, PyNNDescent 0.8.2.
- Engines were loaded together and took turns, a different one first each round.
- For engines with two search settings, the combination was chosen on one half of the questions. Everything was timed on the other half, at the two neighbouring settings either side of the recall in the table, and read off between them.
- Rivals got their best build settings found. SymphonyQG was built with effort 200 (its authors' benchmark setting), 400 and 1,000, with 32 or 64 links and 4, 8 or 32 bits. Effort 1,000 is in the tables: it makes SymphonyQG about 7% faster at 95% recall and over 50% faster at 99% on the OpenAI embeddings, for about twice the build time. PAG used its paper's settings; more links or more levels did not help. For FAISS, 14 setups were tried in the first release and the best is raced here. Sketchwalk ran with its defaults.
- Earlier runs on another Xeon, against SymphonyQG at effort 200, put the top-10 lead anywhere from 1.8x to 2.5x, and the lead over Glass (not rerun here) at 4.3x to 4.4x, both at 95%.
- A set of 226,766 other OpenAI embeddings, never used while building, gave 2.3x over SymphonyQG at effort 200 and 3.6x over GINGER at the top 10, at 95%.
- Raw logs are in `bench/results/logs`. Files there named `earlier_*` are from before the final race. Those of the first release are in `bench/first_release_results`.

## Two newer rivals, added 2 January 2027

FAISS 1.16 has a new graph index, PiPNN, and [DEG-QG](https://github.com/Visual-Computing/DynamicExplorationGraph) (deglib 0.3.3) came out in September 2026. Both were raced in a later sitting on a 2.1 GHz Xeon of the same kind, one core, top 10 at 95% recall. Searches a second:

| | Sketchwalk | FAISS PiPNN, best setup found | FAISS setup from the table above, same sitting | DEG-QG |
|---|---|---|---|---|
| OpenAI embeddings | **33,849** | 4,506 (7.5x) | 4,200 (8.0x) | about 8,500 (4x) |
| SIFT1M | **65,472** | 12,640 (5.2x) | 11,807 (5.6x) | not raced |

- PiPNN was built with 32 links on both, plus 20, 48 and 64 on the OpenAI embeddings, with full, 8-bit and 4-bit vectors. 32 links with 8 bits did best.
- The table above keeps the older, faster FAISS figure from its own sitting, so the lead it claims is the smaller one.
- With AVX-512 switched off in FAISS, PiPNN was about 1.4 times as fast as the older FAISS setup on SIFT1M and level on the OpenAI embeddings. So on chips without AVX-512 the lead over FAISS is probably smaller than the one below.
- DEG-QG was tried with 32 links, 4 and 8 bits, in a shorter race than the others.

## Other chips

The same races were run on twelve of GitHub's hosted test machines, one core, against SymphonyQG at its authors' effort of 200. Going by the tests above, effort 1,000 would take roughly 7% off these leads. Figures are how many times faster Sketchwalk was at 95% recall, OpenAI embeddings then SIFT1M.

| Chip | Top 10 | Top 100 |
|---|---|---|
| AMD EPYC 9V45 (AVX-512) | 2.2x, 3.3x | 1.8x, 2.7x |
| Intel Xeon 6973P-C (AVX-512), two machines | 1.9x to 2.0x, 1.95x to 2.1x | 1.6x to 1.7x, 1.7x |
| Intel Xeon 6975P-C (AVX-512) | 1.8x, 2.1x | 1.7x, 1.8x |
| Intel Xeon 8573C (AVX-512), two machines | 1.7x, 2.2x | 1.5x to 1.6x, 1.9x |
| AMD EPYC 9V74 (AVX-512) | 1.2x, 2.1x | 1.1x, 1.7x |
| AMD EPYC 7763 (no AVX-512), two machines | 1.2x, 1.8x | 1.0x, 1.4x |
| ARM Neoverse V3 | 1.0x, 1.3x | 1.15x, 1.4x |
| ARM Neoverse N2 | 1.0x, 1.0x | 1.1x, 1.1x |

Over the best FAISS setup raced there, the top-10 lead was 3.9x to 8.1x on the Intel and AMD chips and 3.3x to 3.8x on ARM. FAISS's newer PiPNN graph (see below), Glass, PyNNDescent and PAG were not raced there. Intel's SVS would not build on the AMD chips and has no ARM version. The twelfth machine, a third EPYC 7763, ran the version before the no-AVX-512 path was rewritten and lost to SymphonyQG, which is why that path exists.

## What it does not show

- **It is not shown to be the fastest engine in the world.** It beat the engines in the table, at the settings tried, on up to a million vectors, at up to 99% recall.
- **Part of the lead comes from answering questions in batches.** With one question at a time it is 1.5 to 1.6 times as fast as SymphonyQG at 95% recall, for the top 10, and 1.4 to 1.8 times at 99%.
- **Batches use Intel's AMX instructions when the chip has them.** On an earlier version, switching AMX off cost about 10% on the OpenAI embeddings at 95% recall, and about 5% or less on SIFT1M.
- **Vectors of very different lengths are harder.** A few extreme ones are handled. If lengths vary a hundredfold across the whole set, expect to raise `slack` a lot, and SymphonyQG does better there. Normalised embeddings are not affected.
- **The first release could lose a few items.** Trimming links could leave a vector that no search was able to reach. On 120,000 Cohere embeddings that was 58 by cosine and 552 by plain distance. On both datasets in the tables it was none, so no figure here changes. Since January 2027 a build ends by linking every vector back in. A vector can still be hard to find without being cut off, and many small adds can leave a few out of reach until the index has grown by an eighth or `compact()` runs after a delete.
- **Building is quicker on one set and slower on the other.** With four threads here: 40 seconds on the OpenAI embeddings against 50 for SymphonyQG at effort 200, but 71 against 58 on SIFT1M. The same pattern held on every other chip. SymphonyQG at effort 1,000 took 98 and 156. GINGER took 38 on the OpenAI embeddings.
- **It trades memory for speed on short vectors:** 1,865 bytes per SIFT vector, over three times the raw data. GINGER needs 262. On the OpenAI embeddings it takes 5,587, less than the raw 6,144, but GINGER needs 2,633.
- **On ARM, and on the OpenAI embeddings without AVX-512, the lead is small or nil.** See [Other chips](#other-chips). The ARM inner loops have had none of this tuning.
- **It is young.** Data must fit in memory. You can't search while adding. It suits vectors of about 8 numbers or more.

## Run the benchmark

```
cd bench
python get_data.py                                                            # about 2.5 GB
python rivals/build.py oai sw sq8_r32_e1000 pag_1000_32_128 fa_ivf192 fa_hnsw # engine names are listed in rivals/lib.py
python rivals/run.py oai 5 sw sq8_r32_e1000 pag_1000_32_128                   # K=100 in front for the top 100
python rivals/run.py oai 5 sw fa_ivf192 fa_hnsw
python rivals/no_avx512.py oai 5 sw sq8_r32_e200 fa_ivf192                    # with AVX-512 off, see the top of that file
```

Needs `faiss-cpu`, `rabitqlib` and `pyarrow`, plus whichever other engines you name. [PAG](https://github.com/KejingLu-810/PAG) and [GINGER](https://github.com/google/ginger) are built from source. The scripts of the first release (`bench.py`, `final.py`) are still there. `docs/` is the demo page and `demo/` is the code that makes it.

## Built on

[SymphonyQG](https://arxiv.org/html/2411.12229) (Gou et al.), NGT-QG, RaBitQ (Gao and Long), Vamana, the graph in DiskANN (Subramanya et al.), and the stopping rule from [Distance Adaptive Beam Search](https://arxiv.org/abs/2505.15636). The correction has close earlier relatives in FINGER (Chen et al.) and GINGER. The demo uses the all-MiniLM-L6-v2 model (Apache 2.0) and text from Simple English Wikipedia (CC BY-SA 4.0).

The code is under the MIT licence. The demo's model and text keep their own: see [THIRD_PARTY.md](THIRD_PARTY.md).

Directed by Arzim Asmil, who set the goal and the bar, chose what to back, pushed past a first version that fell short, had every claim audited in depth and decided what was good enough. Engineered by autonomous AI agents (Claude Opus 5.6 and Fable 5.2).
