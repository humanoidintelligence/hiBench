"""Write the 10 LIBERO-Mem ``.pruned_init`` files from the LIBERO-Mem-Raw demos.

Upstream ships ``.pruned_init`` files for 4 of the 10 tasks. LIBERO-Mem's eval
(``scripts/mem_6_run_evaluation_env_pred.py``) restores the ``init_state`` of each of
the 120 episodes ``demo_1 .. demo_120`` of ``<task>_demo.hdf5`` in the
`LIBERO-Mem-Raw <https://huggingface.co/datasets/libero-mem/LIBERO-Mem-Raw>`_ dataset.
This writes them, in demo order, as ``(120, n_qpos)`` float64 arrays (``torch.save``,
the format LIBERO loads). For the 4 shipped tasks the result equals upstream's file.

    python -m hibench.benchmarks.libero_mem.init_states <raw_dir> <out_dir>

``hibench setup libero_mem`` runs it (see ``install.toml``). It needs h5py, numpy and
torch, so it runs in the suite's environment, not at import of the benchmark.
"""

from __future__ import annotations

import os
import sys

from hibench.benchmarks.libero_mem.tasks import TASKS

#: The LIBERO-Mem-Raw revision the demos are taken from (2025-11 upload).
RAW_REVISION = "61917674055e8b1cbbfd22c1b54c28d20c1a1584"


def task_names() -> list[str]:
    return [t[0] for t in TASKS]


def write(raw_dir: str, out_dir: str) -> None:
    import h5py
    import numpy as np
    import torch

    os.makedirs(out_dir, exist_ok=True)
    for name in task_names():
        with h5py.File(os.path.join(raw_dir, name + "_demo.hdf5"), "r") as f:
            data = f["data"]
            keys = sorted(data, key=lambda k: int(k.split("_")[-1]))
            states = np.stack([np.asarray(data[k]["init_state"][()], dtype=np.float64)
                               for k in keys])
        torch.save(states, os.path.join(out_dir, name + ".pruned_init"))
        print(f"{name}: {states.shape}")


def fetch(raw_dir: str) -> None:
    from huggingface_hub import hf_hub_download

    for name in task_names():
        hf_hub_download("libero-mem/LIBERO-Mem-Raw", f"{name}_demo.hdf5", repo_type="dataset",
                        revision=RAW_REVISION, local_dir=raw_dir)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit("usage: python -m hibench.benchmarks.libero_mem.init_states "
                         "<raw_dir> <out_dir>")
    fetch(args[0])
    write(args[0], args[1])


if __name__ == "__main__":
    main()
