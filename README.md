# Direction-Optimizing BFS — OpenMP Scalability Study

Benchmarking the OpenMP-parallel **Direction-Optimizing Breadth-First Search** kernel from the
[GAP Benchmark Suite](https://github.com/sbeamer/gapbs) across 1–4 threads and three workload sizes.
Course project for **High Performance Computing**, King Mongkut's Institute of Technology Ladkrabang (KMITL), 2026.

**Headline result:** about **2.4× speedup at 3 threads**. Adding a 4th thread gives **no further gain**, so parallel efficiency drops from 81% to 59%. The speedup curve is the same for every workload size.

![Speedup](experiments/figures/speedup.png)

---

## Team

| Member | Role |
|---|---|
| [Mr.Yokphon Ninbarun] | Algorithm analysis: top-down / bottom-up BFS, α–β switching heuristic, OpenMP usage in `src/bfs.cc` |
| [Mr.Siraphop Limkraisarn] | [Experiment execution: server setup, workload calibration (n = 440 ≈ 20 s), 120 benchmark runs] |
| [Mr. Sivakorn Sukchomthong] | [Data analysis: timing collection, speedup / efficiency / CV computation, result interpretation] |

## Algorithm

Direction-optimizing BFS (Beamer et al., SC'12) switches between two strategies, one BFS level at a time:

| Step | How it works | Frontier stored as | Cheap when |
|---|---|---|---|
| **Top-down** (`TDStep`) | Each frontier vertex visits its neighbors and claims unvisited ones with an atomic compare-and-swap | Queue (`SlidingQueue`) | The frontier is small |
| **Bottom-up** (`BUStep`) | Each *unvisited* vertex scans its neighbors and stops at the first one found in the frontier | Bitmap | The frontier is large (it covers most edges) |

**Switching rule** (`DOBFS`, with α = 15 and β = 18):
- Switch to bottom-up when the edges leaving the frontier exceed the unexplored edges ÷ α.
- Switch back to top-down when the frontier holds fewer than *n* ÷ β vertices.

**OpenMP:**
- **Top-down** uses `#pragma omp parallel` with `omp for reduction(+:scout_count) nowait`. Threads claim parents with `compare_and_swap` and write discoveries into per-thread `QueueBuffer`s, which are flushed in bulk, so threads never contend on a single shared queue.
- **Bottom-up** uses `#pragma omp parallel for reduction(+:awake_count) schedule(dynamic, 1024)`. It needs no atomics, because each vertex writes only its own parent entry.

## Experimental Setup

| Item | Value |
|---|---|
| Machine | KVM virtual machine, 4 vCPU (Intel Xeon E5-2650 v2), 7.8 GB RAM, otherwise idle during the runs |
| OS / Compiler | Ubuntu 24.04.4 LTS, g++ 13.3.0 (GAPBS default flags: `-O3 -fopenmp`) |
| Graph | Synthetic Kronecker graph, scale 20 (`-g 20`, 2²⁰ ≈ 1M vertices) |
| Threads | 1, 2, 3, 4 (`OMP_NUM_THREADS`) |
| Workload | 1× = 440 BFS trials (calibrated to ≈ 20 s on 1 thread), 2× = 880, 4× = 1,760 |
| Repetitions | 10 runs per condition, 120 measurements in total |
| Run date | 10 Oct 2026 |

## Results

Times are the mean of 10 runs, in seconds. Every condition has a coefficient of variation (CV) below 5%.

| Threads | 1× time | 2× time | 4× time | Speedup (1× / 2× / 4×) | Efficiency (1× / 2× / 4×) |
|---|---|---|---|---|---|
| 1 | 21.00 ± 0.98 | 42.55 ± 1.07 | 85.43 ± 1.31 | 1.00 / 1.00 / 1.00 | 100% / 100% / 100% |
| 2 | 11.75 ± 0.10 | 23.24 ± 1.09 | 46.99 ± 1.38 | 1.79 / 1.83 / 1.82 | 89% / 92% / 91% |
| 3 | 8.65 ± 0.26 | 17.49 ± 0.57 | 35.74 ± 1.46 | **2.43 / 2.43 / 2.39** | 81% / 81% / 80% |
| 4 | 8.93 ± 0.36 | 18.28 ± 0.56 | 35.33 ± 1.04 | 2.35 / 2.33 / 2.42 | 59% / 58% / 60% |

<p>
<img src="experiments/figures/runtime.png" width="49%">
<img src="experiments/figures/efficiency.png" width="49%">
</p>

### Key findings

1. **Good scaling up to 3 threads.** The speedup reaches 1.8× at 2 threads and 2.4× at 3 threads, with efficiency still around 80%.
2. **The 4th thread adds nothing.** At 4 threads the time stays the same or gets slightly worse (1× workload: 8.65 s → 8.93 s), so efficiency falls to about 59%.
3. **Workload size does not change the speedup.** Doubling the workload doubles the time (21.0 → 42.5 → 85.4 s, about 2.0× per step), and the speedup curves overlap. This is expected: the workload adds *more BFS trials on the same graph*, so each trial behaves the same way.
4. **The overhead grows with thread count.** The Karp–Flatt metric (the experimentally determined serial fraction) stays near 0.10–0.12 for 2–3 threads, then jumps to about 0.23 at 4 threads. A true serial fraction would stay constant, so the jump points to overhead or contention that grows with the thread count.

### Likely causes of the plateau (hypotheses, not yet isolated)

- **Every vCPU is busy.** With 4 threads on a 4-vCPU VM, the OS, the hypervisor and the OpenMP runtime have no spare core. Any preemption stalls the barrier at the end of each BFS level.
- **Memory-bound access pattern.** BFS does very little computation per edge and reads memory irregularly, so the threads share and saturate the memory bandwidth.
- **The vCPUs may share physical cores.** The host Xeon E5-2650 v2 has Hyper-Threading, so vCPUs can land on sibling threads of the same core.
- **Per-level synchronization.** Each level ends with a barrier, and the many short levels late in a BFS make this overhead more visible.

The way to check these is to pin threads with `OMP_PROC_BIND`/`OMP_PLACES`, profile memory bandwidth, and repeat the runs on bare-metal hardware.

## How to Reproduce

```bash
# build
make bfs

# one measurement: scale-20 Kronecker graph, 440 BFS trials, 4 threads
OMP_NUM_THREADS=4 ./bfs -g 20 -n 440

# regenerate the summary table and figures from the raw data
pip install pandas matplotlib
python3 experiments/scripts/plot_results.py
```

## Repository Layout

```
├── README.md                  ← this file
├── GAPBS_README.md            ← original GAPBS documentation
├── LICENSE                    ← original GAPBS license (retained)
├── src/  Makefile  test/      ← GAPBS source code
└── experiments/
    ├── scripts/plot_results.py   ← summary statistics and plots
    ├── results/raw_data.csv      ← all 120 measurements
    ├── results/summary.csv       ← mean, SD, CV, speedup, efficiency, Karp–Flatt
    └── figures/                  ← runtime.png, speedup.png, efficiency.png
```

## Videos

- [Algorithm walkthrough](ttps://www.youtube.com/watch?v=ZIx42Oknlgs)

## Credits

The BFS implementation and benchmark harness are by Scott Beamer et al., from the
[GAP Benchmark Suite](https://github.com/sbeamer/gapbs), used under its original license (see `LICENSE`).

> S. Beamer, K. Asanović, D. Patterson. *Direction-Optimizing Breadth-First Search.* SC 2012.
> S. Beamer, K. Asanović, D. Patterson. *The GAP Benchmark Suite.* arXiv:1508.03619, 2015.
