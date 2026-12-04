#CONTRACTION REWRITE TIMING TEST (2026-12-02). One GPU; no gauge field; nothing is written to disk, the result is the printed table.
#A new version of contraction_line_timing_test/contraction_line_timing_test.py (which stays as it is). Read that test's README first.
#
#What the first test found (Delta job 24848938): the five production lines take 0.587 s (a09m310 size) and 1.384 s (a06m310 size) on one A100,
#only 55 % of the production's "CONTRACT ALL" (1.06 s and 2.52 s), and their time follows the BYTES COPIED, not the operations: cupy copies the
#propagator-sized arrays several times for every sink gamma. Two questions follow, and this test answers both.
#
#QUESTION 1: how fast are the same numbers when the lines are rewritten so that fewer copies are made?
#    ORDERING A = the production: lines 289, 293, 297, 298, 299 of
#        a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py   (md5 93906d35)
#    ORDERING C = the rewrite (each change marked CHANGE below):
#        1. pion: the sum over the colors does not depend on any gamma, so it is done once at each site as a matrix product, and the
#           3 sink gammas x 3 source gammas are then one more matrix product: 9 numbers per site instead of 3 x 16;
#        2. proton: the sink gammas go through ONE call (an index n on C Gamma_sink) instead of a loop: what does not depend on the gamma
#           (the copies of the propagator, its product with epsilon) is then done once instead of three times. --gamma_group 1 keeps the
#           same lines with one sink gamma per call (less memory);
#        3. proton: the second Wick term is the first one with two spin indices exchanged (no second contraction);
#        4. proton: the source gamma is contracted at the site, before the sum over sites with the 99 phases (3 x 16 numbers per site
#           instead of 256). The first Wick term is asked for with the source spins i, j last, so that this step needs no copy.
#    The script prints the seconds of every line, the totals, the largest difference between the orderings (rounding: a few 1e-14 or smaller;
#    a wrong line gives ~1) and the GPU memory each ordering needed.
#
#QUESTION 2: why do the same lines take 1.8 times longer inside the production? The production process has QUDA and MPI initialized. --state:
#    plain              nothing else in the process (as the first test)
#    prefer_l1          the one device setting QUDA makes when it starts, set by hand: cudaDeviceSetCacheConfig(cudaFuncCachePreferL1)
#                       (QUDA lib/targets/cuda/device.cpp), here through the driver call cuCtxSetCacheConfig(2)
#    quda               PyQUDA + QUDA initialized on this GPU exactly as the production does (core.init), before the arrays are made
#    quda_prefer_none   as quda, then the cache setting put back to the driver's default (0)
#If "quda" gives the production's time and "plain" does not, the cause is in what QUDA's start changes; "prefer_l1" and "quda_prefer_none"
#then say whether it is that one setting (and putting it back is the fix).
#
#Not the production (as in the first test): random propagators of the production shape [w, t, z, y, x', spin, spin, color, color] of one GPU;
#w is the lower / upper half of the x axis (a sum over all sites does not depend on how the sites are labelled); only the "plain" case
#(all 99 momenta, q = 0) gets its source gamma in ordering A; the source weight (one number per q) is left out.
#
#Run (job script contraction_rewrite_timing_test.sh):  python contraction_rewrite_timing_test.py --L 48 --Lt_local 18 --nt_chunk 1
import os
import argparse
import numpy as np
from time import perf_counter
from opt_einsum import contract

try:
    import cupy as xp
    from cupy.cuda.runtime import deviceSynchronize
except ImportError:      # a machine without a GPU (the Mac): numpy, to check that the orderings give the same numbers; its times mean nothing
    xp = np
    def deviceSynchronize():
        pass

parser = argparse.ArgumentParser()
parser.add_argument("--L", type=int, default=48)             # spatial size: 32 (a09m310), 48 (a06m310), 64 (a04m310)
parser.add_argument("--Lt_local", type=int, default=18)      # time slices on one GPU: 24 (a09m310 on 4 GPUs), 18 (a06m310 on 8 GPUs), 4 (a04m310 on 48 GPUs)
parser.add_argument("--nt_chunk", type=int, default=1)       # time slices per contraction step: 4 (a09m310 production), 1 (a06m310 and a04m310)
parser.add_argument("--gamma_group", type=int, default=3)    # ordering C, proton: sink gammas per call: 3 (all in one call) or 1 (one at a time, less memory)
parser.add_argument("--state", default="plain")              # plain | prefer_l1 | quda | quda_prefer_none (see the header)
parser.add_argument("--repeat", type=int, default=3)         # timed passes; one more pass runs first as a warm-up and is not reported
args = parser.parse_args()
L, Lt, nt_chunk, gamma_group = args.L, args.Lt_local, args.nt_chunk, args.gamma_group
assert L % 2 == 0, "L must be even"
assert gamma_group in (1, 3), "gamma_group must be 1 or 3"
assert args.state in ("plain", "prefer_l1", "quda", "quda_prefer_none"), "unknown --state"
assert args.state == "plain" or xp is not np, "the states other than plain need the GPU"

print(f"======== contraction rewrite timing test: local lattice {L} x {L} x {L} x {Lt} (one GPU), nt_chunk {nt_chunk}, gamma_group {gamma_group}, state {args.state}, {args.repeat} timed passes ========")
print(f"array library: {xp.__name__} {xp.__version__}, CUPY_ACCELERATORS = {os.environ.get('CUPY_ACCELERATORS')}")


#======== the state of the process (QUESTION 2) ========
if args.state in ("quda", "quda_prefer_none"):
    from pyquda_utils import core
    core.init([1, 1, 1, 1], resource_path=os.environ["QUDA_RESOURCE_PATH"])      # as init_quda in tools/pt2_comm_tools.py, with a grid of one GPU
if xp is not np:
    import ctypes
    xp.zeros(1)                                              # cupy's first use of the GPU: from here on this process has its CUDA context
    cuda_driver = ctypes.CDLL("libcuda.so.1")                # the NVIDIA driver library, already loaded by cupy
    cache_config = ctypes.c_int(-1)
    status = cuda_driver.cuCtxGetCacheConfig(ctypes.byref(cache_config))
    print(f"cache preference of the CUDA context as found: {cache_config.value}   (0 none = the driver's default, 1 shared memory, 2 L1 cache = what QUDA sets, 3 equal; call status {status}, 0 = success)")
    if args.state == "prefer_l1":
        print("cuCtxSetCacheConfig(2) returns", cuda_driver.cuCtxSetCacheConfig(2), "  (0 = success)")
    if args.state == "quda_prefer_none":
        print("cuCtxSetCacheConfig(0) returns", cuda_driver.cuCtxSetCacheConfig(0), "  (0 = success)")
    status = cuda_driver.cuCtxGetCacheConfig(ctypes.byref(cache_config))
    print(f"cache preference of the CUDA context during the test: {cache_config.value}   (call status {status})")


#======== gamma matrices: PyQUDA's DeGrand-Rossi matrices (pyquda/gamma.py), Gamma(n) = g1^n0 g2^n1 g3^n2 g4^n3, n = 8 n3 + 4 n2 + 2 n1 + n0 ========
g1 = np.array([[0, 0, 0, 1j], [0, 0, 1j, 0], [0, -1j, 0, 0], [-1j, 0, 0, 0]])
g2 = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=complex)
g3 = np.array([[0, 0, 1j, 0], [0, 0, 0, -1j], [-1j, 0, 0, 0], [0, 1j, 0, 0]])
g4 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=complex)
one = np.eye(4, dtype=complex)
Gamma = [(g1 if n & 1 else one) @ (g2 if n & 2 else one) @ (g3 if n & 4 else one) @ (g4 if n & 8 else one) for n in range(16)]
assert np.array_equal(Gamma[15], np.diag([1, 1, -1, -1])), "g5 must be diag(1, 1, -1, -1)"
G4, G5, charge = xp.asarray(Gamma[8]), xp.asarray(Gamma[15]), xp.asarray(Gamma[10])      # g4, g5 and C = g2 g4, as in the production
gamma_list = [xp.asarray(Gamma[15]), xp.asarray(Gamma[7]), xp.asarray(Gamma[14])]          # G5, G5G4, G1G5: the interpolators of the direction-x production
eps_color = np.zeros((3, 3, 3), dtype=complex)                                             # as make_eps in tools/pt2_comm_tools.py
eps_color[0,1,2] = eps_color[1,2,0] = eps_color[2,0,1] = +1
eps_color[0,2,1] = eps_color[2,1,0] = eps_color[1,0,2] = -1
eps_color = xp.asarray(eps_color)


#======== the 99 sink momenta and their phases (as in the first test) ========
#pf_plain_list of the setup: [[px, py, pz] for px in [0,-1,1] for py in [0,-1,1] for pz in range(-2, 9)], labels as seen from the boost direction.
#Direction x: the label (a, b, c) is the lattice momentum (c, a, b). Phase of the production: exp(-2 pi i p.(x - x_src) / L). Momentum index p = (ia * 3 + ib) * 11 + ic.
x_src, y_src, z_src = 5, 9, 14                                # any source position
transverse_list = np.array([0, -1, 1])
boost_list = np.arange(-2, 9)
site = np.arange(L)
phase_y = xp.asarray(np.exp(-2j * np.pi * np.outer(transverse_list, site - y_src) / L))                              # (a:3, y:L)
phase_z = xp.asarray(np.exp(-2j * np.pi * np.outer(transverse_list, site - z_src) / L))                              # (b:3, z:L)
phase_x = xp.asarray(np.exp(-2j * np.pi * np.outer(boost_list, site - x_src) / L).reshape(11, 2, L // 2))            # (c:11, w:2, x':L/2), x = w L/2 + x'
pf_phases_plain = contract("ay,bz,cwx->abcwzyx", phase_y, phase_z, phase_x).reshape(99, 2, 1, L, L, L // 2)
pf_phases_plain = xp.ascontiguousarray(xp.broadcast_to(pf_phases_plain, (99, 2, Lt, L, L, L // 2)))                  # (p:99, w:2, t:Lt, z:L, y:L, x':L/2)


#======== two random propagators of the production shape on one GPU ========
xp.random.seed(20261201)
shape = (2, Lt, L, L, L // 2, 4, 4, 3, 3)
prop1 = xp.random.standard_normal(shape) + 1j * xp.random.standard_normal(shape)      # (w:2, t:Lt, z:L, y:L, x':L/2, spin:4, spin:4, color:3, color:3)
prop2 = xp.random.standard_normal(shape) + 1j * xp.random.standard_normal(shape)      # same shape
print(f"one propagator: {prop1.nbytes / 1e9:.2f} GB, the 99 phases: {pf_phases_plain.nbytes / 1e9:.2f} GB, sites on this GPU: {2 * Lt * L * L * (L // 2)}")

#the gammas as lists, for ordering C
CG_sink_list       = xp.stack([charge @ gamma_sink for gamma_sink in gamma_list])                                  # (n:3, g:4, h:4)   proton: C Gamma_sink
G5G_sink_list      = xp.stack([G5 @ gamma_sink for gamma_sink in gamma_list])                                      # (n:3, j:4, k:4)   pion: G5 Gamma_sink
CG_source_list     = xp.stack([charge @ gamma_source for gamma_source in gamma_list])                              # (s:3, i:4, j:4)   proton: C Gamma_source
GbarG5_source_list = xp.stack([G4 @ gamma_source.conj().T @ G4 @ G5 for gamma_source in gamma_list])               # (s:3, l:4, i:4)   pion: Gamma_bar_source G5
#CHANGE 1 needs the two gammas of the pion as one constant matrix: row = the four spins (j, i, k, l) left open by the color sum, column = (sink gamma n, source gamma s)
pion_gammas = contract("njk,sli->jiklns", G5G_sink_list, GbarG5_source_list).reshape(256, 9)                       # ([j, i, k, l]:256, [n, s]:9)

labels_A = ["diquark                                    (line 289)",
            "pion, with its phase sum                   (line 293)",
            "proton first Wick term                     (line 297)",
            "proton second Wick term                    (line 298)",
            "proton phase sum, 256 numbers per site     (line 299)",
            "source gamma, plain case only         (lines 348-351)"]
labels_C = ["pion: color sum at the site, then the 9 gamma pairs",
            "diquark, sink gammas in one call",
            "proton first Wick term, source spins last",
            "proton second Wick term from the first",
            "proton source gamma at the site",
            "phase sums with the 99 phases (144 + 9 numbers per site)"]
label_pion_einsum = "pion with einsum instead (comparison, not in the total)"
times_A, times_C, times_pion_einsum = [], [], []      # one entry per timed pass
memory_base = memory_A = memory_C = 0                  # bytes held by cupy's pool, measured in the warm-up pass

for i_pass in range(args.repeat + 1):

    if i_pass == 0 and xp is not np:      # warm-up pass: start each ordering from an emptied pool, to see how much memory it takes
        xp.get_default_memory_pool().free_all_blocks()
        memory_base = xp.get_default_memory_pool().total_bytes()      # the two propagators, the phases and the small arrays

    #================================ ORDERING A: the production lines ================================
    time_A = dict.fromkeys(labels_A, 0.0)
    pion_A   = xp.empty((3, 3, 99, Lt), "<c16")             # (gamma_sink:3, gamma_source:3, p:99, t:Lt)
    proton_A = xp.empty((3, 3, 4, 4, 99, Lt), "<c16")       # (gamma_sink:3, gamma_source:3, l:4, k:4, p:99, t:Lt)
    for i_gamma_sink, gamma_sink in enumerate(gamma_list):

        CG_sink, G5G_sink = charge @ gamma_sink, G5 @ gamma_sink
        pion_open_plain   = xp.empty((4, 4, 99, Lt), "<c16")          # (4,4,99,Lt_local)
        proton_open_plain = xp.empty((4, 4, 4, 4, 99, Lt), "<c16")    # (4,4,4,4,99,Lt_local)
        for tc in range(0, Lt, nt_chunk):
            ts = slice(tc, tc + nt_chunk)
            p1, p2, ph = prop1[:, ts], prop2[:, ts], pf_phases_plain[:, :, ts]

            deviceSynchronize(); s = perf_counter()
            diquark = contract("def,gh,wtzyxhjeb,wtzyxgida->wtzyxijabf", eps_color, CG_sink, p2, p2)
            deviceSynchronize(); time_A[labels_A[0]] += perf_counter() - s

            deviceSynchronize(); s = perf_counter()
            pion_open_plain[..., ts] = contract("pwtzyx,wtzyxjiba,jk,wtzyxklba->lipt", ph, p1.conj(), G5G_sink, p2)
            deviceSynchronize(); time_A[labels_A[1]] += perf_counter() - s

            deviceSynchronize(); s = perf_counter()
            proton_site  = contract("abc,wtzyxijabf,wtzyxlkfc->wtzyxijlk", eps_color, diquark, p2)    # step 1, first term, 256 per site
            deviceSynchronize(); time_A[labels_A[2]] += perf_counter() - s

            deviceSynchronize(); s = perf_counter()
            proton_site -= contract("abc,wtzyxkjcbf,wtzyxlifa->wtzyxijlk", eps_color, diquark, p2)   # step 1, second term
            deviceSynchronize(); time_A[labels_A[3]] += perf_counter() - s

            deviceSynchronize(); s = perf_counter()
            proton_open_plain[..., ts] = contract("pwtzyx,wtzyxijlk->ijlkpt", ph, proton_site)       # step 2
            deviceSynchronize(); time_A[labels_A[4]] += perf_counter() - s
            del diquark, proton_site, p1, p2, ph

        deviceSynchronize(); s = perf_counter()
        for i_gamma_source, gamma_source in enumerate(gamma_list):
            gamma_source_bar = G4 @ gamma_source.conj().T @ G4
            CG_source = charge @ gamma_source
            pion_A[i_gamma_sink, i_gamma_source]   = contract("li,lipt->pt", gamma_source_bar @ G5, pion_open_plain)       # (99, Lt_local)
            proton_A[i_gamma_sink, i_gamma_source] = contract("ij,ijlkpt->lkpt", CG_source, proton_open_plain)             # (4, 4, 99, Lt_local)
        deviceSynchronize(); time_A[labels_A[5]] += perf_counter() - s

    if i_pass == 0 and xp is not np:
        del pion_open_plain, proton_open_plain
        memory_A = xp.get_default_memory_pool().total_bytes() - memory_base      # what ordering A took on top (blocks in use + blocks cupy kept)
        xp.get_default_memory_pool().free_all_blocks()

    #================================ ORDERING C: the rewrite ================================
    time_C = dict.fromkeys(labels_C, 0.0)
    pion_C, proton_C = xp.empty_like(pion_A), xp.empty_like(proton_A)
    for tc in range(0, Lt, nt_chunk):
        ts = slice(tc, tc + nt_chunk)
        p1, p2, ph = prop1[:, ts], prop2[:, ts], pf_phases_plain[:, :, ts]
        nt = p2.shape[1]                                              # time slices in this step
        n_site = 2 * nt * L * L * (L // 2)                            # sites in this step

        #CHANGE 1 (pion): the color sum at each site as a matrix product, then the 3 x 3 gamma pairs as one more matrix product
        deviceSynchronize(); s = perf_counter()
        p1_conj = p1.conj().reshape(n_site, 16, 9)                                                                 # (site, [j, i]:16, [b, a]:9)
        p2_colors_first = xp.ascontiguousarray(p2.transpose(0, 1, 2, 3, 4, 7, 8, 5, 6)).reshape(n_site, 9, 16)     # (site, [b, a]:9, [k, l]:16)
        pion_colors_summed = p1_conj @ p2_colors_first                                                             # (site, [j, i]:16, [k, l]:16)
        pion_src = (pion_colors_summed.reshape(n_site, 256) @ pion_gammas).reshape(2, nt, L, L, L // 2, 3, 3)      # (w, t, z, y, x', n:3, s:3)
        deviceSynchronize(); time_C[labels_C[0]] += perf_counter() - s
        del p1_conj, p2_colors_first, pion_colors_summed

        deviceSynchronize(); s = perf_counter()
        pion_C[..., ts] = contract("pwtzyx,wtzyxns->nspt", ph, pion_src)                                           # (n:3, s:3, p:99, t)
        deviceSynchronize(); time_C[labels_C[5]] += perf_counter() - s
        del pion_src

        for g0 in range(0, 3, gamma_group):
            gs = slice(g0, g0 + gamma_group)                          # the sink gammas of this call: all three, or one

            #CHANGE 2 (proton): the sink gammas in one call
            deviceSynchronize(); s = perf_counter()
            diquark = contract("def,ngh,wtzyxhjeb,wtzyxgida->nwtzyxijabf", eps_color, CG_sink_list[gs], p2, p2)    # (n, w, t, z, y, x', i, j, a, b, f)
            deviceSynchronize(); time_C[labels_C[1]] += perf_counter() - s

            #first Wick term as in the production, with the source spins i, j asked for last (CHANGE 4 then needs no copy)
            deviceSynchronize(); s = perf_counter()
            proton_site = contract("abc,nwtzyxijabf,wtzyxlkfc->nwtzyxlkij", eps_color, diquark, p2)                # (n, w, t, z, y, x', l, k, i, j)
            deviceSynchronize(); time_C[labels_C[2]] += perf_counter() - s
            del diquark

            #CHANGE 3: second term = -(first term with i <-> k) (rename the colors a <-> c in line 298), so first - second = first + first(i <-> k)
            deviceSynchronize(); s = perf_counter()
            proton_site = proton_site + contract("nwtzyxlikj->nwtzyxlkij", proton_site)                            # a new array (never +=: the two sides overlap)
            deviceSynchronize(); time_C[labels_C[3]] += perf_counter() - s

            #CHANGE 4: the source gamma at the site, on the last two axes (i, j): 3 x 16 numbers per site and sink gamma instead of 256
            deviceSynchronize(); s = perf_counter()
            proton_src = xp.tensordot(proton_site, CG_source_list, axes=([8, 9], [1, 2]))                          # (n, w, t, z, y, x', l, k, s:3)
            deviceSynchronize(); time_C[labels_C[4]] += perf_counter() - s
            del proton_site

            deviceSynchronize(); s = perf_counter()
            proton_C[gs][..., ts] = contract("pwtzyx,nwtzyxlks->nslkpt", ph, proton_src)                           # (n, s:3, l, k, p:99, t)
            deviceSynchronize(); time_C[labels_C[5]] += perf_counter() - s
            del proton_src
        del p1, p2, ph

    if i_pass == 0 and xp is not np:
        memory_C = xp.get_default_memory_pool().total_bytes() - memory_base      # what ordering C took on top (blocks in use + blocks cupy kept)

    #================================ comparison, not part of ordering C: the pion of CHANGE 1 written with einsum ================================
    #the three sink gammas in one call, then the source gamma at the site: fewer new lines than the matrix products above, timed to choose between the two
    time_pion_einsum = 0.0
    pion_einsum = xp.empty_like(pion_A)
    for tc in range(0, Lt, nt_chunk):
        ts = slice(tc, tc + nt_chunk)
        p1, p2, ph = prop1[:, ts], prop2[:, ts], pf_phases_plain[:, :, ts]
        deviceSynchronize(); s = perf_counter()
        pion_site = contract("wtzyxjiba,njk,wtzyxklba->nwtzyxli", p1.conj(), G5G_sink_list, p2)                    # (n, w, t, z, y, x', l:4, i:4)
        pion_src = contract("sli,nwtzyxli->wtzyxns", GbarG5_source_list, pion_site)                                # (w, t, z, y, x', n:3, s:3)
        deviceSynchronize(); time_pion_einsum += perf_counter() - s
        pion_einsum[..., ts] = contract("pwtzyx,wtzyxns->nspt", ph, pion_src)                                      # not timed: the same phase sum as in ordering C
        del pion_site, pion_src, p1, p2, ph

    if i_pass > 0:      # pass 0 is the warm-up
        times_A.append(time_A)
        times_C.append(time_C)
        times_pion_einsum.append(time_pion_einsum)


#======== the orderings must give the same numbers ========
print("CHECK, largest |difference| / largest |A| (rounding: a few 1e-14 or smaller at the production sizes; a wrong line gives ~1):")
print(f"    pion,   ordering C              - A: {float(abs(pion_C - pion_A).max() / abs(pion_A).max()):.1e}")
print(f"    pion,   einsum comparison       - A: {float(abs(pion_einsum - pion_A).max() / abs(pion_A).max()):.1e}")
print(f"    proton, ordering C              - A: {float(abs(proton_C - proton_A).max() / abs(proton_A).max()):.1e}")


#======== the table: seconds per contraction section (one source smearing x one sink smearing, 3 sink gammas x 3 source gammas) ========
total_A = np.median([sum(time_A.values()) for time_A in times_A])
total_C = np.median([sum(time_C.values()) for time_C in times_C])
print(f"SECONDS PER CONTRACTION SECTION, {L} x {L} x {L} x {Lt}, nt_chunk {nt_chunk}, gamma_group {gamma_group}, state {args.state}: every timed pass, then the median and its share of the total of A")
print("ORDERING A (production lines)")
for label in labels_A:
    passes = [time_A[label] for time_A in times_A]
    print(f"    {label:58s}" + "".join(f"{seconds:9.4f}" for seconds in passes) + f"   median {np.median(passes):8.4f}  {100 * np.median(passes) / total_A:5.1f} %")
print(f"    {'TOTAL of A':58s}" + "".join(f"{sum(time_A.values()):9.4f}" for time_A in times_A) + f"   median {total_A:8.4f}")
print("ORDERING C (rewrite)")
for label in labels_C:
    passes = [time_C[label] for time_C in times_C]
    print(f"    {label:58s}" + "".join(f"{seconds:9.4f}" for seconds in passes) + f"   median {np.median(passes):8.4f}  {100 * np.median(passes) / total_A:5.1f} %")
print(f"    {'TOTAL of C':58s}" + "".join(f"{sum(time_C.values()):9.4f}" for time_C in times_C) + f"   median {total_C:8.4f}   A / C = {total_A / total_C:.2f}")
print(f"    {label_pion_einsum:58s}" + "".join(f"{seconds:9.4f}" for seconds in times_pion_einsum) + f"   median {np.median(times_pion_einsum):8.4f}")
print("The production's CONTRACT ALL on Delta, to compare with the TOTAL of A: 1.06 s (a09m310, 32 x 32 x 32 x 24, nt_chunk 4), 2.52 s (a06m310, 48 x 48 x 48 x 18, nt_chunk 1), 1.32 s (a04m310, 64 x 64 x 64 x 4, nt_chunk 1), 0.84 s / 0.91 s (a06m310, 48 x 48 x 48 x 6, nt_chunk 1 / 4)")
if xp is not np:
    print(f"GPU MEMORY held by cupy (in use + kept, an upper bound of what was needed): propagators and phases {memory_base / 1e9:.1f} GB, ordering A + {memory_A / 1e9:.1f} GB, ordering C + {memory_C / 1e9:.1f} GB")
    print("CUDA libraries loaded in this process:")
    libraries = sorted({line.split()[-1] for line in open("/proc/self/maps") if any(name in line for name in ("cublas", "cutensor", "cudart", "libquda", "libcuda."))})
    for library in libraries:
        print("    " + library)
