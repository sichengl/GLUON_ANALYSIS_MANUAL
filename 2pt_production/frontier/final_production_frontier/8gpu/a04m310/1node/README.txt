No code here. On one gpuA100x8 node (8 GPUs, 64^3 x 24 sites each) QUDA's own fields alone are ~29 GB per GPU (gauge and clover in three precisions,
multigrid null vectors and coarse operators: ~4.5 kB/site, estimate), one 12-column complex128 propagator is 14.5 GB per GPU, and a solve with
one column at a time adds ~10 GB of solver workspace: ~54 GB before any smearing or contraction. Even the most host-memory-heavy variant
(hostpark_phases, mrhs 1) is ~68 GB per GPU against 40 GB. The smallest t-only layouts that can fit are 2node (16 GPUs) with hostpark or 3node.

Frontier: the GCDs have 64 GB, still below the ~68 GB of hostpark_phases (estimate, mrhs 1), so one node is not tried here either.

2026-11-30: probe_quda_memory/ measures only QUDA's own memory on one Frontier node (read, HYP, multigrid setup, one-column solves; no 2pt work).
The measured node tests give QUDA ~51 GB per GCD here (fit), so the 2pt code itself cannot fit on one node; the probe checks whether QUDA's peak
leaves room (below ~60 GB) for a version that keeps every propagator in host memory.
