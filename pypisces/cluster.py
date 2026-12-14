"""Start a local dask cluster sized from the batch job (SLURM / PBS) or the machine.

Why: with the default threaded scheduler, reading many netCDF files is held back by
the HDF5 lock and by Python's GIL. A cluster of *process* workers reads files in
parallel (``open_nemo`` then switches to ``parallel=True`` on its own) and shows a
dashboard with what is being computed.

>>> import pypisces as pp
>>> client = pp.start_cluster()            # n_workers / memory from the job, or the machine
>>> client.dashboard_link
>>> pp.stop_cluster()
"""
from __future__ import annotations

import os

_CLIENT = None


def _int_env(*names):
    for n in names:
        v = os.environ.get(n, "")
        try:
            if v:
                return int(str(v).split("(")[0].split(",")[0])
        except ValueError:
            pass
    return None


def job_resources():
    """Return ``dict(cores=..., memory_bytes=..., source=...)`` for this job / machine.

    Looks at SLURM (``SLURM_CPUS_PER_TASK``, ``SLURM_CPUS_ON_NODE``, ``SLURM_MEM_PER_NODE``,
    ``SLURM_MEM_PER_CPU``), PBS (``NCPUS``, ``PBS_NCPUS``), the CPU affinity of the process
    and the memory limit of the cgroup, then the machine.
    """
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    source = "machine"
    job = _int_env("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "PBS_NCPUS", "NCPUS")
    if job:
        cores, source = min(cores, job), ("slurm" if "SLURM_JOB_ID" in os.environ else "pbs")
    mem = None
    mpn = _int_env("SLURM_MEM_PER_NODE")                 # MB
    mpc = _int_env("SLURM_MEM_PER_CPU")
    if mpn:
        mem = mpn * 2**20
    elif mpc:
        mem = mpc * 2**20 * cores
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(path).read().strip()
            if v.isdigit() and int(v) < 2**60:
                mem = min(mem, int(v)) if mem else int(v)
                break
        except OSError:
            pass
    if mem is None:
        try:
            import psutil
            mem = psutil.virtual_memory().total
        except ImportError:
            mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return dict(cores=int(cores), memory_bytes=int(mem), source=source)


def start_cluster(n_workers=None, threads_per_worker=1, memory_fraction=0.85, dashboard=True,
                  local_directory=None, verbose=True, **kwargs):
    """Start (or return the running) dask ``LocalCluster`` with process workers.

    Parameters
    ----------
    n_workers : int, optional
        Default: the cores of the job (SLURM / PBS) or the machine, divided by
        ``threads_per_worker``.
    threads_per_worker : int
        1 (default) is best for netCDF reading; 2-4 helps for numpy-heavy work.
    memory_fraction : float
        Share of the job / machine memory given to the workers (split evenly).
    local_directory : str, optional
        Where workers spill to disk; default ``$TMPDIR`` (job scratch on most HPC).
    **kwargs
        Passed to ``distributed.LocalCluster``.

    Returns
    -------
    distributed.Client — also made the default scheduler, so every ``.compute()``,
    ``.load()`` and pypisces diagnostic uses it.
    """
    global _CLIENT
    try:
        from distributed import Client, LocalCluster
    except ImportError as e:
        raise ImportError("start_cluster needs dask.distributed: pip install 'dask[distributed]'") from e
    if _CLIENT is not None and _CLIENT.status == "running":
        return _CLIENT
    res = job_resources()
    tpw = max(1, int(threads_per_worker))
    nw = int(n_workers) if n_workers else max(1, res["cores"] // tpw)
    mem = int(res["memory_bytes"] * memory_fraction / nw)
    kw = dict(n_workers=nw, threads_per_worker=tpw, processes=True, memory_limit=mem,
              local_directory=local_directory or os.environ.get("TMPDIR"))
    if not dashboard:
        kw["dashboard_address"] = None
    kw.update(kwargs)
    cluster = LocalCluster(**kw)
    _CLIENT = Client(cluster)
    if verbose:
        print(f"dask cluster: {nw} workers x {tpw} thread(s), {mem / 2**30:.1f} GiB each "
              f"(resources from {res['source']})"
              + (f"\ndashboard: {_CLIENT.dashboard_link}" if dashboard else ""))
    return _CLIENT


def stop_cluster():
    """Close the cluster started by :func:`start_cluster` (back to the threaded scheduler)."""
    global _CLIENT
    if _CLIENT is not None:
        cluster = _CLIENT.cluster
        _CLIENT.close()
        if cluster is not None:
            cluster.close()
    _CLIENT = None
