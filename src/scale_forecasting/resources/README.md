# Resource Sizing & Hardware Translation (`src/scale_forecasting/resources/`)

This subpackage translates per-cell resource profiles ([`profiling/`](../profiling/README.md)) and regional quota headroom ([`quota/`](../quota/README.md)) into concrete worker, executor, and accelerator requests across all Python and AutoML compute surfaces. Every function here is pure offline arithmetic (zero cloud I/O), verified deterministically in [`tests/unit/test_resources.py`](../../../tests/unit/test_resources.py).

```mermaid
flowchart TD
    prof["1. WorkloadProfile<br/>CPU · RSS · GPU VRAM · wall time"]
    cfg["1. RunConfig.compute<br/>machine_type · gpu_type · workers"]
    cat["1. Hardware Catalog (catalog.py)<br/>n1..a2 VMs · T4/L4/A100 GPUs"]

    slot["2. Per-Task Slot Sizing (slot.py)<br/>TaskCPUs · TaskMemoryMB · GPUFraction<br/>(headroom + thread pinning)"]

    subgraph targets["3. Surface-Specific Fleet Plans"]
        dp["Dataproc Spark<br/>serverless.py (Serverless)<br/>cluster.py (GCE Cluster)"]
        ray["Ray Pools (fleet.py)<br/>Ray on Vertex AI & GKE<br/>(autoscale min/max)"]
        vtx["Direct & AutoML<br/>Vertex · GCE · GKE · AutoML<br/>(catalog.py + slot.py)"]
    end

    audit["4. audit.py<br/>Plan-vs-Actual Sizing Telemetry<br/>(stamped on run_registry)"]

    prof & cfg & cat --> slot
    slot --> dp & ray & vtx
    dp & ray & vtx --> audit
```

---

## Modules in This Subpackage

These seven modules cover machine/GPU catalogs, per-cell slot sizing, runtime fleet planners, and plan-vs.-actual telemetry:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting the hardware catalog, slot sizer, fleet planners, and sizing audit helpers. |
| [`catalog.py`](./catalog.py) | Single source of truth for Compute Engine (GCE) machine shapes (`n1`, `n2`, `n2d`, `e2`, `c2`, `g2`, `a2`) and all 4 GPU types (`T4`, `L4`, `A100`, `A100_80GB`). |
| [`slot.py`](./slot.py) | Computes per-cell `TaskSlot` (`num_cpus`, `memory_bytes`, `gpu_fraction`) from Resident Set Size (RSS) profiles while reserving OS headroom and pinning Basic Linear Algebra Subprograms (BLAS) threads. |
| [`serverless.py`](./serverless.py) | Translates `WorkloadProfile` and `RunConfig` into Dataproc Serverless Spark driver, executor, dynamic allocation, and L4 GPU properties. |
| [`cluster.py`](./cluster.py) | Sizes ephemeral Dataproc GCE clusters (`ClusterSizingPlan`) with one fat executor per VM, GPU allocation, and quota-bounded worker counts. |
| [`fleet.py`](./fleet.py) | Sizes Ray on Vertex AI and Google Kubernetes Engine (GKE) worker pools (`RayFleetPlan`) using workload demand, config caps, and regional quota. |
| [`audit.py`](./audit.py) | Builds structured `sizing_audit_entry` payloads stamped onto `run_registry.run_telemetry` for post-run plan-vs.-actual analysis. |

---

## Reference Links

- **Throughput benchmarks, node density math & regional quota guide:** [`docs/quota_and_scale.md`](../../../docs/quota_and_scale.md)
- **Workload profiling & measurement subpackage:** [`src/scale_forecasting/profiling/README.md`](../profiling/README.md)
