# StorIQ: a two-tier storage simulation

A university storage system modelled in Python with SimPy: a small primary server that fills up, a large secondary server behind it, and a migration policy that decides which files move to the archive and when.

The project asks one question: does automatic migration to a second tier actually reduce rejected uploads, or does it only move the problem around? It answers with 30 paired replications of three strategies and a paired t-test on the difference.

## The three strategies

| Strategy | What it does |
| --- | --- |
| No Migration | Everything stays on the primary server until it is full; uploads that do not fit are rejected. |
| FIFO / Oldest First | When the primary passes 85% full, the oldest files move to secondary until it is back at 70% or less. |
| Intelligent Priority | Files are ranked by importance, then access count, then last access time. Importance 5 files are protected and never moved. |

A requested file that lives on secondary is restored to primary if there is room under the 85% threshold.

## How it works

`storiq.py` (and the notebook it comes from) is one discrete-event simulation per strategy:

- `Server` holds a capacity and a set of files; `add_file` refuses a file that does not fit.
- `File` carries size, creation time, last access time, access count and importance.
- `SimState` builds one experiment: two servers, a SimPy `Resource` with capacity 1 for requests, and the records.
- Requests arrive as a Poisson process (exponential inter-arrival times) between t=10 and t=35. Each request is an upload or a download; uploads and downloads take time proportional to size (40 GB/time unit for uploads, 20 GB/time unit for retrieval), and each request waits in a single FIFO queue.
- Every strategy runs on the same generated data for a given seed, so the comparison is paired.
- `run_multiple_replications` runs 30 seeds, reports mean, standard deviation and a 95% confidence interval for each metric, then `paired_strategy_tests` runs `scipy.stats.ttest_rel` of each strategy against No Migration on the same 30 seeds.

## How to run

```bash
pip install -r requirements.txt
mkdir -p results && cd results && python ../storiq.py
```

That writes the tables to `results/*.csv`, the charts to `results/figures/*.png`, and prints the comparison, the 30-run summary and the paired t-tests. The notebook `StorIQ_simulation.ipynb` is the same code, cell by cell, if you prefer to read it in Colab or Jupyter.

## Results

One run (seed 42, 15 initial files, 47 requests):

| Experiment | Rejected uploads | Migrations | Primary used (GB) | Secondary used (GB) | Average wait |
| --- | --- | --- | --- | --- | --- |
| No Migration | 14 | 0 | 99.74 | 0.00 | 1.39 |
| FIFO / Oldest First | 0 | 24 | 67.89 | 95.36 | 2.19 |
| Intelligent Priority | 0 | 27 | 73.18 | 90.07 | 2.10 |

Across 30 replications (mean over seeds 42 to 71):

| Experiment | Rejected uploads | Migrations | Primary used (GB) | Secondary used (GB) | Average wait |
| --- | --- | --- | --- | --- | --- |
| No Migration | 13.83 | 0.00 | 99.29 | 0.00 | 1.67 |
| FIFO / Oldest First | 0.00 | 25.47 | 75.63 | 87.88 | 2.99 |
| Intelligent Priority | 0.00 | 26.47 | 76.38 | 87.12 | 2.95 |

All 18 paired t-tests against No Migration came out significant at p < 0.05:

- Rejected uploads: t = 15.95, p < 0.001 for both strategies. Migration removes rejections entirely.
- Primary used: t = 19.28 (FIFO) and 20.77 (Intelligent), p < 0.001. The primary stops sitting at 99% and settles near 76%.
- Average waiting time: t = -9.76 (FIFO) and -10.11 (Intelligent), p < 0.001. Migration costs waiting time, about 1.3 time units on average, because a download of an archived file has to wait for the restore.
- Important files migrated: 0 for Intelligent Priority against 3 for FIFO in the single run, which is the protection rule working.

The honest summary: migration removes rejected uploads and keeps the primary from filling, and it pays for that with slower requests. Between the two policies, Intelligent Priority migrates slightly more often and keeps protected files on the primary, at essentially the same waiting time.

Charts from the run are in this repository as `figure_1_average_waiting_time.png` to `figure_5_storage_network.png`: waiting time, rejected uploads, storage on both servers, system utilization, and the two-server flow diagram.

## Files

| File | What it is |
| --- | --- |
| `StorIQ_simulation.ipynb` | The simulation notebook: settings, classes, strategies, replications, statistics, charts. |
| `storiq.py` | The same cells joined into one runnable script; `plt.show()` is replaced by saving the figures. |
| `Person5_File_Migration.ipynb` | The migration module on its own: threshold check, oldest-first selection, migrate, restore, log, and its own assertions. |
| `storiq_summary.csv` | One run of the three experiments side by side. |
| `storiq_replication_results.csv` | All 90 rows: 30 seeds × 3 strategies. |
| `storiq_replication_summary.csv` | Mean, standard deviation and 95% interval per strategy over the 30 replications. |
| `storiq_paired_statistical_tests.csv` | The 18 paired t-tests against No Migration. |
| `requests_*.csv`, `migrations_*.csv`, `priority_ranking_*.csv` | Per-request and per-migration records from the single run. |
| `figure_*.png` | The charts drawn by the run. |
| `requirements.txt` | simpy, numpy, pandas, scipy, matplotlib, networkx. |

The CSV tables and the PNG charts in this repository are the output of the run described above. Running the script again writes fresh copies to `results/` and `results/figures/`.

## Notes and limits

- One processing resource, one queue: the model measures storage policy, not server parallelism.
- File sizes, arrival rate and capacities are fixed constants at the top of the notebook; change them there.
- The 95% intervals are normal-approximation intervals on the replication means, not bootstrap intervals.
