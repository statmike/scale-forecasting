# Quota and scale

**How much Google Cloud quota do you need to forecast N series?** This page answers that question using timings measured on live cloud runs rather than rules of thumb.

The core takeaway: **this platform hits Google Cloud quota limits long before it hits architectural limits.** A default Google Cloud project handles tens of thousands of series comfortably; past that, additional speed comes from raising regional vCPU or GPU quota rather than tweaking config flags. Use the numbers below to request the right quota *before* a large run needs it.

---

## 1. The arithmetic

Three simple equations govern every run's wall-clock time and quota footprint. The diagram below traces how cell count and model family placement map onto each Google Cloud quota pool.

```mermaid
flowchart TD
    Workload["1. Workload<br/>Series × Models = Cells"]
    Fits["2. Backtest Multiplier<br/>Cells × (Folds + 1) = Total Fits"]
    Split{"3. Family Placement<br/>(compute.families)"}

    GCE["Compute Engine Quota<br/>Spark · GCE · GKE<br/>(CPUS · NVIDIA_*_GPUS)"]
    VTX["Vertex AI Quota<br/>Ray · Vertex CustomJob · AutoML<br/>(custom_model_training_*)"]
    BQS["BigQuery Slots<br/>BigQuery-Native SQL<br/>(Zero VM / GPU Quota)"]

    Workload --> Fits --> Split
    Split --> GCE & VTX & BQS
```

**Cells.** The basic unit of work is one *cell* — one model fitted to one time series:

```text
cells = series x models
fits  = cells x (folds + 1)
```

For example, 10,000 series × 6 models equals 60,000 cells. **The `+ 1` is easy to overlook:** every backtest fold fits on truncated history, and then the model fits one final time on the full history to produce the published forecast. Setting `n_folds: 2` therefore runs three fits per cell — roughly triple the work of a no-backtest run.

On live runs comparing the same 10,000-series config with and without two backtest folds (`all_families_10k` vs `all_families_10k_full`), the deep-learning family climbed from **6,582 s to 18,372 s (`2.79x`)**. It lands just below `3.0x` because fold fits see shorter history prefixes; `--feasibility` calculates that exact multiplier for your panel as `full_fit_equivalents` (`2.94` on four years of daily history at two folds). Use `folds + 1` to size your fleet and `full_fit_equivalents` to estimate spend. Folds never multiply the **cell** count; see [the configuration reference](configuration_reference.md#computeprofile--measured-compute-profiling).

**Throughput.** Because cells are independent, throughput scales linearly with fleet size:

```text
wall clock = cells / (nodes x cells-per-minute-per-node)
```

**Quota.** Worker nodes draw from regional vCPU allowances, and GPU nodes additionally draw from per-accelerator allowances:

```text
vCPUs needed = (worker nodes x vCPUs per worker) + vCPUs for the head/driver node
```

---

## 2. What one node actually delivers

Every row in the table below measures the same 400,000-cell workload (100,000 series × 4 models on Ray across 20 × `n1-standard-8` workers). The current anchor is `ray-100k-3fbc82fe3b6d` from the [validation ledger](validation.md); its superseded predecessor illustrates the throughput jump from per-core slot scheduling ([§5](#5-cores-are-the-unit-and-it-took-a-bug-to-find-out)).

| Run | Cells | Wall clock | Cells/min | Per node |
| :--- | :--- | :--- | :--- | :--- |
| 2026-09-03, pre-fix (superseded run) | 400,000 | 19,069 s (5 h 18 m) | 1,259 | 63 |
| 2026-09-05, post-fix (superseded run) | 400,000 | 6,290 s (1 h 45 m) | 3,816 | 191 |
| **2026-09-10, current architecture (`ray-100k-3fbc82fe3b6d`)** | 400,000 | **7,405 s (2 h 3 m)** | **3,241** | **162** |

For a mixed `statistical` + `ml` workload on 8-vCPU nodes, plan at the conservative end of the measured range:

> **160–190 cells per minute per 8-vCPU node — plan at ~162** (roughly 20 cells per vCPU per minute).

The 18 % spread between the last two rows comes from autoscaler ramp-up (`ray_cpu_min_nodes` climbing toward `ray_cpu_max_nodes`). Planning on the low end (`162`) keeps your schedule realistic across runs.

The table below breaks down per-cell fit times across the four models in that run (on ~4 years of daily history).

| Model | Family | Avg fit | p95 fit |
| :--- | :--- | :--- | :--- |
| `holtwinters` | statistical | 0.41 s | 0.49 s |
| `theta` | statistical | 0.42 s | 0.87 s |
| `xgboost` | ml | 0.75 s | 0.88 s |
| `sarimax` | statistical | 1.68 s | 2.41 s |

Your throughput shifts with the model mix: `sarimax` takes 4x longer per cell than `theta` on identical data, and longer series histories take proportionally longer.

**Deep learning runs in a much slower regime.** `neuralprophet` measures **21–65 s per fit** — roughly 50x slower than sub-second statistical models. At its default `n_lags=0` setting, it uses only a few hundred parameters, allocates about **87 KB of GPU memory** (`0.0005 %` of a 16 GiB T4), and spends **93–99.6 % of wall clock on a single CPU core**. Controlled A/B runs showed CPU nodes outperforming GPU nodes on identical configs ([§3](#deep-learning-is-on-a-separate-much-lower-ceiling)).

The table below compares measured `neuralprophet` throughput per `n1-standard-8` node (30,000 fits across 12 nodes, end-to-end wall clock).

| `n1-standard-8` node (7 usable cores) | `neuralprophet` fits/min per node | Measured on |
| :--- | :--- | :--- |
| **CPU** | **10.1** | `neuralprophet-ab-cpu-f4bfff3b39e9` (2026-09-11) |
| GPU, one T4 attached | 7.9 | `neuralprophet-ab-gpu-e530eea3a755` (2026-09-10) |

Both numbers are measured on full wall clock across 30,000 fits and match the `7.6` and `8.2` GPU rates observed on `all_families_10k` and `all_families_10k_full`. With GPU worker calibration packing seven cells per card (`all-families-10k-a0f6797d69c1`), mixed runs reach **9.0 fits/min per node**, so every GPU projection below stays comfortably conservative.

---

## 3. The table

The table below translates series count into expected wall clock and vCPU quota for a mixed **6-model, 1-fold** statistical + ML workload on `n1-standard-8` workers (8 vCPUs each) with one `n1-highmem-32` head node (32 vCPUs).

| Series | Cells | Wall clock on a **default 200-vCPU** project (20 nodes) | Nodes for a **~1-hour** run | vCPUs to request |
| :--- | :--- | :--- | :--- | :--- |
| **10** | 60 | seconds | 1 | 40 — **default is fine** |
| **100** | 600 | seconds | 1 | 40 — **default is fine** |
| **1,000** | 6,000 | ~2 min | 1 | 40 — **default is fine** |
| **10,000** | 60,000 | ~16 min | 6 | 80 — **default is fine** |
| **100,000** | 600,000 | **~2.6 hours** | 53 | **~460** |
| **1,000,000** | 6,000,000 | **~26 hours** | 524 | **~4,225** |

> [!WARNING]
> **Add the start-up floor to the top two rows.** Provisioning a cluster takes **10–15 minutes** regardless of how little work you then give it. At 10 or 100 series the compute is instant and the wall clock is essentially all start-up. That floor does not scale, so it disappears into the noise by 10,000 series — which is why iterating on config works better against a few hundred series than a few dozen.

Read it as two separate questions.

**"Can I do this at all today?"** — column 3. A stock project runs 10,000 series in about a quarter
of an hour and 100,000 series over an afternoon. Both are useful; neither needs a support ticket.
This is why the demonstration configs in `configs/` top out at 10,000 series: it is the largest
scale that a default project runs comfortably, which makes it the largest scale a reader can
*reproduce*.

**"How much quota to make it fast?"** — columns 4 and 5. Wanting 100,000 series in an hour rather
than two and a half means asking for roughly **460 vCPUs**, a bit over 2x a default allowance —
small enough to be a routine request. A million series in an hour is ~4,200 vCPUs and is a
conversation with your account team, not a form.

The relationship is linear in both directions, so interpolate freely: **halve the wall clock, double
the quota.**

### Deep learning is on a separate, much lower ceiling

`neuralprophet` fits ~50x slower than a statistical model, so the deep-learning family is the
hardest limit in this product wherever you put it. **On CPU nodes it draws on the same regional vCPU
allowance as everything else** — the looser of the two ceilings, and the shipped default. Route it to
GPU and it moves onto an accelerator allowance roughly an order of magnitude tighter, and **which**
allowance depends on the runtime:

| Deep-learning runtime | Quota metric | Typical default |
|---|---|---|
| Spark on a **Dataproc** cluster / **Compute Engine (`gce`)** | `NVIDIA_T4_GPUS` / `GPUS_ALL_REGIONS` (Compute Engine) | **4** |
| **Ray on Vertex** / **Vertex AI `CustomJob` (`vertex`)** | `custom_model_training_nvidia_t4_gpus` (Vertex AI) | **12** |

These are separate pools in separate services. Raising one does nothing for the other, and the
`gcloud compute regions describe` recipe below shows only the first — see
[§4](#4-which-quotas-and-where) for how to read the Vertex one. The Vertex allowance is also far more
regionally uneven than the Compute Engine one: on the project used for the
[validation ledger](validation.md) it is 12 in `us-central1` but **2** in both `us-east1` and
`us-west1`, so a failover region may be a third of the capacity you sized for.

At **7.6 fits/min per GPU node** and **10.1 fits/min per CPU node** — both measured, see below — one
deep-learning model over the same series counts, *without* backtesting (with `n_folds: 2`, multiply
by three):

| Series | On **4 GPU nodes** (Dataproc T4 default) | On **12 GPU nodes** (Ray T4 default) | On **20 CPU nodes** (reference-config cap) | Nodes for a **~1-hour** run, CPU / GPU |
|---|---|---|---|---|
| **100** | ~3 min | ~1 min | under a minute | 1 / 1 |
| **1,000** | ~33 min | ~11 min | ~5 min | 2 / 3 |
| **10,000** | **~5.5 hours** | ~1.8 hours | **~50 min** | 17 / 22 |
| **100,000** | **~55 hours** | ~18 hours | **~8.3 hours** | 165 / 219 |
| **1,000,000** | ~23 days | ~7.6 days | **~3.4 days** | 1,650 / 2,193 |

Read the CPU column first, because it is the shipped default and it wins twice. It is faster per
node, and its nodes come out of a far looser pool: 20 CPU workers is where the reference configs cap
themselves to stay inside a 200-vCPU Compute Engine allowance, and on Ray the same fleet bills to
`custom_model_training_cpus`, whose `us-central1` default is 2,200. Getting to 165 CPU nodes is a
routine vCPU request. Getting to 219 T4s is not.

**A default project runs out of deep-learning headroom somewhere around 10,000–20,000 series** for a
run you are willing to sit through, an order of magnitude before it runs out of headroom for the
statistical and ML families. This is why `all_families_10k.json` is the largest config here that
includes `neuralprophet`. If you do route the family to GPU, it pins `ray_gpu_max_nodes: 12`, the
Vertex default for `us-central1`; it previously pinned `4`, which was the Compute Engine number
applied to a Ray run by mistake and left two-thirds of the allowance unused. If you deploy to a
region with a smaller Vertex allowance, lower it — the pool starts at `ray_gpu_min_nodes` and a
`max` above your quota is not an error, just a ceiling the autoscaler never reaches.

**Where the two anchors come from, and why neither is "per T4".** The GPU figure replaces an
extrapolation from runs of 100 series or fewer, in which cluster start-up was a large fraction of
the span. On 2026-09-04 `all_families_10k.json` fit **10,000 `neuralprophet` series across a
twelve-node T4 fleet in 1 h 50 m** — 91 fits/min for the fleet, 7.6 per node. The 10,000-series GPU
row above is therefore not a projection; it is that run. `all_families_10k_full.json` re-measured it
the next day at 3 fits per cell and landed at **8.2**, which is the same number: the anchor is per
*fit*, and backtesting buys more of them. Both were once written "per T4" because each node carried
exactly one card — but the card is not what produces the rate, so the label was wrong and the
arithmetic was right. The 2026-09-10 A/B GPU arm, on the same twelve-node shape, independently gives
**7.9 fits/min per node**.

`neuralprophet-ab-cpu-f4bfff3b39e9` landed **30,000 `neuralprophet` fits across twelve `n1-standard-8` CPU nodes in 14,828 s** on 2026-09-11 (121 fits/min fleetwide, **10.1 per node**) versus 19,054 s on the identical GPU arm (`neuralprophet-ab-gpu-e530eea3a755`) with one T4 per node. Both arms completed all 10,000 cells with Weighted Absolute Percentage Error (WAPE) identical to ten decimal places.

**A second comparison on a Dataproc cluster reached the same verdict.** Across 3,000 cells on four workers (`neuralprophet-ab-cluster-cpu-a402414abf5e` vs `neuralprophet-ab-cluster-gpu-273d32b553c8`), CPU finished in 158.9 minutes vs. 188.0 on GPU (27.6 vs. 31.7 s/fit, identical `0.3485` mean WAPE). Agreeing across two separate schedulers confirms the result belongs to the model rather than one runtime. All four arms are recorded in the [validation ledger](validation.md) under *the NeuralProphet accelerator A/B*.

Four things about these anchors are worth understanding before you plan with them.

**They are throughput figures, not latency figures.** The average individual fit took 43.5 s on the
2026-09-04 run, which is 1.4 fits/min if you watch a single series — roughly seven fits share each
node, and they contend. Sizing from the per-fit time will over-provision you by about 5x.

**Your GPU pool will run out of cores before it runs out of GPU.** A deep-learning task asks for one
vCPU *and* a fraction of a device, and on the default `n1-standard-8` GPU worker the vCPUs run out
first: 12 nodes give 84 usable cores, so 84 fits run concurrently and the T4s sit at **8.4 of 12
busy** — 70 % — for the whole run. That is not a defect and not the memory bug from
[§5](#5-cores-are-the-unit-and-it-took-a-bug-to-find-out); it is the machine shape.

*It stays true on a wider machine, and that took a second fix.* The fraction a task requests has a
floor, because a card split into slivers is a card nobody is really using. That floor used to be a
flat `0.1` — ten cells per device, whatever the device was bolted to — and since NeuralProphet's
measured footprint is about six millionths of a T4, every auto-calibrated run landed on it. On an
eight-core worker nobody could tell, because seven cores are tighter than ten cells anyway. On a
sixteen-core worker the constant would have been the limit: ten cells, five cores idle, and the run
record naming `device` as the axis to go and fix, when the only thing that could move the number
was the machine type. The floor is now derived from the node's own cores, so a wider GPU worker
buys the density you paid for. Whether you *should* buy one is the question the next two paragraphs
answer, and for `neuralprophet` the answer is no.

**But "8.4 of 12 busy" is reservation accounting, not work.** It is Ray reporting how much of the
*declared* GPU resource is claimed by running tasks, and every one of those claims is a
`gpu_fraction` reservation held by a model that has ~87 KB resident on the card. The remaining 30 %
is not idle silicon you could put to work; the 70 % is not busy silicon either. Earlier versions of
this page read that number as under-utilised hardware and told you to raise
`ray_gpu_machine_type` so each card could be fed more tasks. That advice is withdrawn: feeding more
tasks to a device that is doing ~nothing buys nothing. The measurement that settles it is the A/B
above, where **taking the card away cut 22 % off the wall clock**. If your deep-learning family is
`neuralprophet` at these hyperparameters, the lever is not a bigger GPU worker — it is
`hardware: "cpu"`.

**And this is `neuralprophet` at this data's shape.** A different model, a different device, or
much longer series will move it. The rate is the right starting point precisely because it is now
measured rather than guessed; it is still your own first run that tells you your number. Plan with
these, then measure.

### What `hardware: "gpu"` guarantees, and what it does not

Setting a family to GPU is a statement about **placement**, and the product enforces it. It is not a
statement about **utilisation**, and no platform can enforce that one — utilisation is a property of
your model, not of the machinery around it. Keeping the two apart is what lets this page say "the
card was reached" and "the card was wasted" about the same run without contradicting itself.

**What the contract guarantees.** Three things, checked at three different moments:

| Guarantee | When | Mechanism |
|---|---|---|
| **Provisioning coherence** — the hardware a job is *provisioned onto* is the hardware its cells are *routed to* | plan time, offline | both read one resolver, `resolve_family_compute`, so a fleet and its cells can never disagree. `use_gpu: true` with `families.deep_learning.hardware: "cpu"` therefore buys no accelerator at all, rather than buying one and not using it |
| **Fail fast when the device is not there** | the first cell, on the worker | `worker._require_device`. A cell told `hardware="gpu"` that finds no CUDA device raises immediately, with the service named and the fix spelled out, instead of quietly fitting on the CPU and handing you a correct forecast and a GPU bill |
| **Placement is recorded, never inferred** | every cell | the model writes `device_used` (`cuda` or `cpu`) and `peak_gpu_bytes` onto its `forecast_metadata` row. The verdict below is computed from what was recorded, not from what was requested |

**What it does not guarantee: that the device does any work.** Once a family job's cells are
written, `device_audit` aggregates those recorded facts into one verdict for the job:

| Verdict | Meaning |
|---|---|
| `MISSING_DEVICE` | the family asked for a device and **no** cell reports having run on one |
| `ENGAGED_IDLE` | cells ran on the device and barely touched it |
| `ENGAGED_UTILISED` | cells ran on the device and used a real share of it — currently ≥ 1 % of the card's memory |
| `None` | the family never asked for a device, so there is nothing to judge |

**It warns; it never fails a job.** An idle accelerator still produces a correct run. It is a cost
finding, not a fault, and the product's job is to name it rather than to overrule you. The verdict
lands on the family's `run_jobs` row and surfaces as `device_verdict` in `review.py`.

**How the guarantee is proved, per service.** Placement is proved in *both* directions on each of
the three services that can carry a GPU:

| Service | Positive arm — placement works | Negative arm — the guard fires |
|---|---|---|
| Dataproc Serverless | smoke 03 (L4) | smoke 17 |
| Dataproc cluster | smoke 06 (T4) | smoke 18 |
| Ray on Vertex | smoke 08 (T4) | smoke 19 |

The negative arms hide the card from the worker through the environment seam each service already
exposes, and require the run to **refuse**. They exist because three green positive arms are
indistinguishable from `assert True` without them. Smoke 20 covers the opposite mistake —
`use_gpu: true` against a family overridden to `cpu`, which must complete on CPU having provisioned
no accelerator. All four are in the [validation ledger](validation.md).

**And the same runs *measure* the thing the contract does not guarantee. Every positive arm comes
back `ENGAGED_IDLE`.** That is the honest verdict for `neuralprophet` at `n_lags=0` on all three
services, and it is the observation the A/B above was run to price. The ledger records those GPUs as
*audited*, not as *used*.

So the contract and the recommendation point in the same direction rather than against each other:
`hardware: "gpu"` does exactly what it says, and for `neuralprophet` at these hyperparameters the
right thing to say is `hardware: "cpu"`. See
[the configuration reference](configuration_reference.md) for where that field lives.

---

## 4. Which quotas, and where

Quotas are **regional**, so 200 vCPUs in `us-central1` is independent from 200 in `us-east1`. View or request increases under **Identity and Access Management (IAM) & Admin → Quotas & System Limits**, or inspect your current Compute Engine (GCE) regional allowances via `gcloud`:

```bash
# What you have today
gcloud compute regions describe us-central1 \
  --project="${SF_PROJECT_ID}" \
  --format="table(quotas.metric, quotas.limit, quotas.usage)"
```

The table below lists the Compute Engine quota metrics that bind Dataproc, Compute Engine (`gce`), and Google Kubernetes Engine (GKE) runs.

| Quota metric | What it limits | Typical default |
| :--- | :--- | :--- |
| `CPUS` | Every worker and head/driver vCPU in the region | 200 |
| `NVIDIA_T4_GPUS` | Deep-learning worker nodes **on Dataproc** | 4 |
| `PREEMPTIBLE_NVIDIA_T4_GPUS` | The same, for preemptible pools | 4 |
| `DISKS_TOTAL_GB` | Boot disks across the fleet | 40,960 |
| `IN_USE_ADDRESSES` | Rarely binding — clusters are private | 69 |

**There is no Dataproc capacity quota to look for.** Every `dataproc.googleapis.com` quota caps API request rate rather than hardware — including Dataproc Serverless, whose batch vCPUs draw from regional Compute Engine `CPUS`.

**Ray on Vertex AI draws from separate Vertex AI service quotas** that `gcloud compute` never prints. Query them directly with `gcloud alpha services quota list`:

```bash
# The quota that actually binds a Ray GPU run
gcloud alpha services quota list \
  --service=aiplatform.googleapis.com \
  --consumer="projects/${SF_PROJECT_ID}" \
  --filter="metric:custom_model_training_nvidia_t4_gpus" \
  --format=json
```

Read `effectiveLimit` for your target region under `quotaBuckets`. Checking only Compute Engine quotas can make a project with 12 Vertex T4s appear capped at 4.

**Or let `--quota` check every meter for your config automatically:**

```bash
python -m scale_forecasting.main --config configs/all_families_10k.json --quota
```

```text
quota report for all-families-10k-eb01dcfecfab — candidate regions: us-central1, us-east1, us-west1
  native: on bigquery, no per-job capacity meter to read
  deep_learning on ray/gpu: gpu[1,12]
    us-central1: OK
      quota: gpu pool in us-central1 — aiplatform.googleapis.com/custom_model_training_nvidia_t4_gpus = 12, usable nodes = 12
        this run would saturate at 5000 nodes (10000 cells / 2 per node); the ceiling holds it to 12
        now   12 node(s): ~1h29m
        at    24 node(s): ~45m
    us-east1: UNREACHABLE — the PSC-I network attachment is in us-central1; ...
```

`--quota` is read-only and launches nothing. Wall-clock projections appear whenever a [measured profile](configuration_reference.md) exists for the family; without one you still see the ceiling and throttle ratio.

Ephemeral Dataproc clusters report the same way against Compute Engine meters across their zonal candidates:

```text
  statistical on spark/cluster/gpu: 8 worker(s) + 1 master
    us-central1: CLAMPED
      quota [CLAMPED] compute.googleapis.com/nvidia_t4_gpus allows 4 in us-central1, so the gpu
        pool tops out at 4 node(s) instead of 8
      the cluster would be built with 4 worker(s), not 8
```

**Dataproc Serverless Spark (`spark/serverless`)** meters against three regional Compute Engine quotas: `compute.googleapis.com/disks_total_gb` (400 GB primary shuffle disk per driver/executor), `compute.googleapis.com/cpus`, and (when `use_gpu=true`) `compute.googleapis.com/nvidia_l4_gpus`. When multiple model families launch concurrent Serverless Spark batches inside the same Directed Acyclic Graph (DAG), the regional ceiling is divided across active batches and `spark.dynamicAllocation.maxExecutors` is clamped at submit time so sibling batches never starve each other.

**Vertex AI AutoML (`vertex_automl`)** meters against `aiplatform.googleapis.com/custom_model_training_cpus`. Only BigQuery (`bigquery`, which uses serverless SQL slots) and pre-existing reused clusters skip per-job VM quota checks.

The launcher runs this preflight automatically before launching jobs across all six compute runtimes. Unfit regions are skipped without wasting ~12 minutes on a doomed Ray create, and partially tight regions clamp pool ceilings downward to fit without changing `run_id`. Set `compute.capacity.preflight: false` only when a runner Service Account (SA) lacks `serviceusage.services.get`.

**vCPUs are reported, never clamped.** Compute Engine's regional vCPU pool is shared with every
other VM in the project, so shrinking *your* cluster because something else is using the region is
a decision the product leaves to you — you get the sentence, not a silently smaller fleet. The one
exception is a region that cannot seat even a single worker, which is not a judgement call.

Two things that surprise people:

- **The head node counts.** An `n1-highmem-32` driver consumes 32 vCPUs before a single worker
  starts. On a 200-vCPU project that is 16% of everything you have, which is why the reference
  configs cap CPU workers at 20: `32 + (20 x 8) = 192`, and 200 is the ceiling. **This applies to
  the Dataproc path.** Ray on Vertex bills its vCPUs to `custom_model_training_cpus`, whose
  `us-central1` default is 2,200 — an order of magnitude looser, and the reason a Ray config can
  carry a 12-node GPU pool and a 20-node CPU pool at once (288 vCPU) without CPU ever binding.
- **Vertex's vCPU quota is per machine family.** `custom_model_training_cpus` covers N1 and E2 only;
  `n2`, `n4`, `c2`, `g2`, `a2`, `a3` and `m1` machines each have their own metric
  (`custom_model_training_g2_cpus`, and so on). Reading the N1 meter for a G2 pool reports a number
  about machines your run is not using. The reference configs are all N1, so the default meter is
  the right one unless you change `ray_machine_type`.
- **GPU nodes consume both.** Four T4 workers on `n1-standard-8` cost 4 T4s *and* 32 vCPUs. Raising
  `NVIDIA_T4_GPUS` without also raising `CPUS` will not get you more GPU workers.

When you file the request, ask for the number in the table plus headroom for a concurrent run.
Quota is granted per project and shared across everything in it — two runs at once need two runs'
worth.

---

## 5. Cores are the unit, and it took a bug to find out

This section used to advise the opposite of what it advises now, and the history is worth two
paragraphs because it is the reason to trust the current version.

On `ray-100k-dcc77a9d1e9b`, 37,500 tasks were queued against 20 eight-vCPU nodes and the resource
plan expected 4–8 concurrent cells per node. Measured concurrency was **0.97 cells per node**, flat
across the entire steady state — roughly one core in eight doing arithmetic. With no explanation for
that, the only safe advice was to buy nodes rather than cores.

**The explanation arrived on 2026-09-04.** A live read of a 10,000-series run showed every worker
holding 1.0 of 7.0 CPUs and 17.6 of its 18.1 GiB of memory. Ray schedules on memory as hard as it
schedules on cores, so a task asking for 97 % of a node's memory takes the whole node and the other
six cores are unreachable. The request came from a driver-side sizing pre-pass charging each task
the *driver's* memory footprint rather than a worker's. Fixed the same day, and the identical config
re-run under the fix went from 0.93 to 5.5 concurrent cells per node — **5.9x the density and 3.8x
the wall-clock at identical quota**. `ray-100k-dcc77a9d1e9b` itself was re-run on 2026-09-05 and
came back at 139–140 of 140 cores busy for 2.9x the wall clock, which is what re-anchored
[§2](#2-what-one-node-actually-delivers). Recorded as `ray_slot_memory` in the
[validation ledger](validation.md).

So the advice inverts, and the numbers in this document are the post-fix ones:

- **Cores are the unit.** A node's worth of throughput is its core count divided by the cores a cell
  asks for, and you should expect a fleet to reach it. Twenty `n1-standard-8` workers and ten
  `n1-standard-16` workers are now roughly equivalent for the same vCPU spend; prefer the larger
  node where per-task overhead matters, and the smaller one where a single cell's memory footprint
  is large enough that a big node would be under-filled anyway.
- **Do not size a quota request off node count alone.** Ask for the vCPUs, then check the node shape
  divides into them sensibly.
- **Expect per-cell latency to get worse as density improves, and do not read that as a regression.**
  The re-run above made each `neuralprophet` fit 44 % slower (30.25 s → 43.48 s) while the fleet did
  4.1x the work. What got packed is the **8-vCPU node**, not the card on it — these were GPU nodes,
  but the contention is seven fits sharing seven cores, which is exactly what a well-used node looks
  like. Read the per-fit number as evidence the fleet is full, not as evidence something broke.

**If you see one busy core in N, suspect a memory request before you suspect the scheduler.** The
Ray dashboard's `/api/cluster_status` reports `usageByNode`, and a node pinned this way is obvious
in it: cores idle, memory at the ceiling. The product now names the condition itself —
`RuntimeResourcePlan.binding_axis` lands in the run's telemetry, and both the quota preflight and
the Ray engine print a density note whenever memory and the scheduler disagree about how many cells
fit on a node.

**A footnote on how that note reads on Ray, because it is the opposite of what you might expect.**
The 2026-09-04 fix did not correct the memory request; it stopped making one. A Ray task now asks
for cores and a GPU fraction and nothing else, which means Ray has no memory figure to schedule
against and a memory bound cannot hold a Ray pool below its cores no matter how large the measured
footprint is. The product still *measures* the footprint — it is the honest cost of a cell, and the
thing to look at when a pool thrashes — so when the measurement implies a lower density than the
one Ray will run, the note says so in as many words and tells you the figure is a footprint rather
than a limit. Do not size a Ray fleet off it. On a Dataproc cluster or on Serverless it is a
different story: an executor running N concurrent tasks really is bounded by its heap, memory binds
there for real, and the same note reports it as the constraint it is.

---

## 6. Cheaper than more quota

Before filing for 460 vCPUs, four things cost nothing:

**Run the deep-learning family on CPU.** It is the shipped default and it is the single largest
lever on this page, because the deep-learning family is ~96 % of a mixed run's wall clock when it is
present. A GPU node costs roughly **1.8–1.9x** a CPU node of the same shape, and both A/B runs found
the CPU arm *faster* as well as cheaper: **2.34x the cost per thousand fits on Ray, 2.01x on a
Dataproc cluster**, at identical accuracy. It also moves the family off the tightest quota in your
project and onto the loosest. Set `compute.families.deep_learning.hardware` to `"cpu"`, or leave it
alone — that is already the default. `configs/per_family_runtimes_cpu_demo.json` is a finished
example to copy: it is the GPU demo config with that one word changed.

**Cut cells, not corners.** `fits = series x models x (folds + 1)`. Dropping one expensive model from
a 100,000-series run removes 100,000 cells. Backtesting with 2 folds costs ~2.8x, measured. Both are
one-line config changes, and both are usually the right answer during development — run the full
model set at 1,000 series, then the shortlist at 100,000.

**Let BigQuery-native models carry their share.** `arima_plus` and `timesfm` run *inside* BigQuery,
on BigQuery's own slots, and consume **none** of your Compute Engine quota. A run that mixes them
with Python models gets that family for free in vCPU terms, and it runs concurrently with the rest
of the DAG rather than after it.

**Use a second region — but deploy into it first.** Quota is regional, so if `us-central1` is capped
and the work splits naturally (different business units, say), two runs in two regions have two
independent allowances. This does not speed up a *single* run — `ray_regions` is failover, not
simultaneous execution — but it does raise total throughput across a workload.

The catch is structural: **a private Vertex AI Ray cluster can only launch in the region where its Private Service Connect Interface (PSC-I) network attachment lives**, and Terraform provisions one attachment by default. Listing three `ray_regions` against a single-region deployment leaves two regions returning `UNREACHABLE` in `--quota`; deploy a network attachment in the second region before relying on regional failover.

---

## See also

- [Deploying on GCP](deploying_on_gcp.md) — check your quotas before the first `terraform apply`
- [Configuration reference](configuration_reference.md) — `ray_cpu_max_nodes`, `max_executors`,
  `series_limit`, `bucket_target_cells`
- [Validation ledger](validation.md) — the runs the numbers on this page were measured from
