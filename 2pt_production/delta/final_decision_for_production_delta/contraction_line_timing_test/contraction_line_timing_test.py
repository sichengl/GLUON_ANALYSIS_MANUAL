#CONTRACTION LINE TIMING TEST (2026-12-01). One GPU; no QUDA, no MPI, no gauge field; nothing is written to disk, the result is the printed table.
#
#Question: where do the seconds of one contraction section ("CONTRACT ALL" in the production log) go, and how much is gained by reordering the einsums?
#
#ORDERING A = the production. The five contraction lines are copied from
#    a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py   (md5 93906d35)
#    lines 289 (diquark), 293 (pion), 297 and 298 (the two proton Wick terms), 299 (proton phase sum), with a timer around each one.
#ORDERING B = the same numbers with three changes (each one marked CHANGE below):
#    1. the second Wick term is the first one with two spin indices exchanged, so it is not contracted again;
#    2. the source gamma is contracted at the site, BEFORE the sum over sites with the momentum phases: that sum then runs on
#       3 x 16 numbers per site instead of 256 (proton) and on 3 instead of 16 (pion);
#    3. the sum over sites is timed in two versions: with the array of 99 phases as in the production, and one direction at a time
#       (the 99 momenta are a grid of 3 x 3 x 11, so three small tables are enough). The second version needs the sites in the order
#       t, z, y, x: see the note on w below.
#The script prints the seconds of every line, the totals, and the largest difference between the orderings (it must be rounding: ~1e-15 on
#tiny lattices, a few 1e-14 at the production sizes; a wrong ordering gives ~1).
#
#What is NOT the production here, and why it does not matter for the timing:
#    - the propagators are random numbers of the production shape [w, t, z, y, x', spin, spin, color, color] of one GPU: einsum does the
#      same arithmetic for any numbers;
#    - w is simply the lower / upper half of the x axis here (x = w Lx/2 + x'), not PyQUDA's even / odd sites: a sum over all sites does not
#      depend on how the sites are labelled. That covers ordering A and ordering B with the 99 phases. The sums one direction at a time are
#      different: they use the x phase as a table of (w, x'), which exists here but not for PyQUDA's even / odd arrays (there
#      x = 2 x' + (w + t + z + y) % 2). In the production that version needs the smeared propagators in the order t, z, y, x, which is what
#      the sink smearing has before its last line converts back to even / odd (sink_smear_evenodd: "return latt_info.evenodd(smeared, ...)").
#      So its row is the time IF the production keeps that order after the sink smearing: a bigger change than CHANGE 1 and 2, which work
#      on the arrays as they are;
#    - only the "plain" case (all 99 momenta, q = 0) gets its source gamma in ordering A; the other five cases of the production pick
#      columns of the same arrays (small arrays, 108 short einsum calls per section in the production);
#    - the source weight exp(-i 2pi/Ls q.x_src) / n_spatial_src (one number per q) is left out.
#So the total of ordering A should come out close to, and a little below, the production's "CONTRACT ALL" (Delta: 1.06 s for a09m310 on
#4 A100, 2.52 s for a06m310 on 8 A100). If it does not, this test does not represent the production and its other numbers should not be used.
#
#Run (job script contraction_line_timing_test.sh):  python contraction_line_timing_test.py --L 32 --Lt_local 24 --nt_chunk 4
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
parser.add_argument("--L", type=int, default=32)             # spatial size: 32 (a09m310), 48 (a06m310)
parser.add_argument("--Lt_local", type=int, default=24)      # time slices on one GPU: 24 (a09m310 on 4 GPUs), 18 (a06m310 on 8 GPUs)
parser.add_argument("--nt_chunk", type=int, default=4)       # time slices per contraction step: 4 (a09m310 production), 1 (a06m310 hostpark)
parser.add_argument("--repeat", type=int, default=3)         # timed passes; one more pass runs first as a warm-up and is not reported
args = parser.parse_args()
L, Lt, nt_chunk = args.L, args.Lt_local, args.nt_chunk
assert L % 2 == 0, "L must be even"

print(f"======== contraction line timing test: local lattice {L} x {L} x {L} x {Lt} (one GPU), nt_chunk {nt_chunk}, {args.repeat} timed passes ========")
print(f"array library: {xp.__name__} {xp.__version__}, CUPY_ACCELERATORS = {os.environ.get('CUPY_ACCELERATORS')}")
if xp is not np:
    xp.show_config()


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


#======== the 99 sink momenta and their phases ========
#pf_plain_list of the setup: [[px, py, pz] for px in [0,-1,1] for py in [0,-1,1] for pz in range(-2, 9)], labels as seen from the boost direction.
#Direction x: the label (a, b, c) is the lattice momentum (c, a, b), so a goes with lattice y, b with lattice z, c (11 values) with lattice x.
#Phase of the production: exp(-2 pi i p.(x - x_src) / L). Momentum index p = (ia * 3 + ib) * 11 + ic.
x_src, y_src, z_src = 5, 9, 14                                # any source position
transverse_list = np.array([0, -1, 1])
boost_list = np.arange(-2, 9)
site = np.arange(L)
phase_y = xp.asarray(np.exp(-2j * np.pi * np.outer(transverse_list, site - y_src) / L))                              # (a:3, y:L)
phase_z = xp.asarray(np.exp(-2j * np.pi * np.outer(transverse_list, site - z_src) / L))                              # (b:3, z:L)
phase_x = xp.asarray(np.exp(-2j * np.pi * np.outer(boost_list, site - x_src) / L).reshape(11, 2, L // 2))            # (c:11, w:2, x':L/2), x = w L/2 + x'
#the array of 99 phases on every site of this GPU, as pf_phases_plain of the production
pf_phases_plain = contract("ay,bz,cwx->abcwzyx", phase_y, phase_z, phase_x).reshape(99, 2, 1, L, L, L // 2)
pf_phases_plain = xp.ascontiguousarray(xp.broadcast_to(pf_phases_plain, (99, 2, Lt, L, L, L // 2)))                  # (p:99, w:2, t:Lt, z:L, y:L, x':L/2)


#======== two random propagators of the production shape on one GPU ========
xp.random.seed(20261201)
shape = (2, Lt, L, L, L // 2, 4, 4, 3, 3)
prop1 = xp.random.standard_normal(shape) + 1j * xp.random.standard_normal(shape)      # (w:2, t:Lt, z:L, y:L, x':L/2, spin:4, spin:4, color:3, color:3)
prop2 = xp.random.standard_normal(shape) + 1j * xp.random.standard_normal(shape)      # same shape
print(f"one propagator: {prop1.nbytes / 1e9:.2f} GB, the 99 phases: {pf_phases_plain.nbytes / 1e9:.2f} GB, sites on this GPU: {2 * Lt * L * L * (L // 2)}")
if xp is not np:
    xp.get_default_memory_pool().free_all_blocks()      # give back the blocks used while the random numbers were made: the memory line at the end then counts the test only

#CHANGE 2 needs the source gammas as lists
CG_source_list     = xp.stack([charge @ gamma_source for gamma_source in gamma_list])                              # (s:3, i:4, j:4)   proton: C Gamma_source
GbarG5_source_list = xp.stack([G4 @ gamma_source.conj().T @ G4 @ G5 for gamma_source in gamma_list])               # (s:3, l:4, i:4)   pion: Gamma_bar_source G5

labels_A = ["diquark                                    (line 289)",
            "pion, with its phase sum                   (line 293)",
            "proton first Wick term                     (line 297)",
            "proton second Wick term                    (line 298)",
            "proton phase sum, 256 numbers per site     (line 299)",
            "source gamma, plain case only         (lines 348-351)"]
labels_B = ["diquark                                 (same as A)",
            "pion at the site, with the source gamma",
            "proton first Wick term                  (same as A)",
            "proton second Wick term from the first",
            "proton source gamma at the site",
            "phase sums with the 99 phases (48 + 3 numbers per site)",
            "phase sums one direction at a time"]
times_A, times_B = [], []      # one dictionary {label: seconds} per pass

for i_pass in range(args.repeat + 1):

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

    #================================ ORDERING B: reordered ================================
    time_B = dict.fromkeys(labels_B, 0.0)
    pion_B99,  proton_B99  = xp.empty_like(pion_A), xp.empty_like(proton_A)      # phase sums with the 99 phases
    pion_Bdir, proton_Bdir = xp.empty_like(pion_A), xp.empty_like(proton_A)      # phase sums one direction at a time
    for i_gamma_sink, gamma_sink in enumerate(gamma_list):

        CG_sink, G5G_sink = charge @ gamma_sink, G5 @ gamma_sink
        for tc in range(0, Lt, nt_chunk):
            ts = slice(tc, tc + nt_chunk)
            p1, p2, ph = prop1[:, ts], prop2[:, ts], pf_phases_plain[:, :, ts]
            nt = p2.shape[1]                                          # time slices in this step

            deviceSynchronize(); s = perf_counter()
            diquark = contract("def,gh,wtzyxhjeb,wtzyxgida->wtzyxijabf", eps_color, CG_sink, p2, p2)
            deviceSynchronize(); time_B[labels_B[0]] += perf_counter() - s

            #CHANGE 2 (pion): colors and sink gamma summed at the site as in A, then the source gamma at the site: 3 numbers per site
            deviceSynchronize(); s = perf_counter()
            pion_site = contract("wtzyxjiba,jk,wtzyxklba->wtzyxli", p1.conj(), G5G_sink, p2)                # (w, t, z, y, x', l:4, i:4)
            pion_src  = contract("sli,wtzyxli->swtzyx", GbarG5_source_list, pion_site)                      # (s:3, w, t, z, y, x')
            deviceSynchronize(); time_B[labels_B[1]] += perf_counter() - s

            deviceSynchronize(); s = perf_counter()
            proton_site = contract("abc,wtzyxijabf,wtzyxlkfc->wtzyxijlk", eps_color, diquark, p2)           # first term, as in A
            deviceSynchronize(); time_B[labels_B[2]] += perf_counter() - s

            #CHANGE 1: second term = -(first term with i <-> k) (rename the colors a <-> c in line 298), so first - second = first + first(i <-> k)
            deviceSynchronize(); s = perf_counter()
            proton_site = proton_site + contract("wtzyxkjli->wtzyxijlk", proton_site)                       # a new array (never +=: the two sides overlap)
            deviceSynchronize(); time_B[labels_B[3]] += perf_counter() - s

            #CHANGE 2 (proton): the source gamma at the site: 3 x 16 numbers per site instead of 256
            deviceSynchronize(); s = perf_counter()
            proton_src = contract("sij,wtzyxijlk->swtzyxlk", CG_source_list, proton_site)                   # (s:3, w, t, z, y, x', l:4, k:4)
            deviceSynchronize(); time_B[labels_B[4]] += perf_counter() - s

            #phase sums, version 1: with the array of 99 phases, as in the production
            deviceSynchronize(); s = perf_counter()
            pion_B99[i_gamma_sink][..., ts]   = contract("pwtzyx,swtzyx->spt", ph, pion_src)                # (s:3, p:99, t)
            proton_B99[i_gamma_sink][..., ts] = contract("pwtzyx,swtzyxlk->slkpt", ph, proton_src)          # (s:3, l:4, k:4, p:99, t)
            deviceSynchronize(); time_B[labels_B[5]] += perf_counter() - s

            #CHANGE 3, phase sums, version 2: one direction at a time; the momenta come out as (a, b, c) = p in the order of pf_plain_list
            deviceSynchronize(); s = perf_counter()
            step = contract("ay,swtzyx->swtzax", phase_y, pion_src)                                         # sum over y: (s, w, t, z, a:3, x')
            step = contract("bz,swtzax->swtbax", phase_z, step)                                             # sum over z: (s, w, t, b:3, a:3, x')
            pion_Bdir[i_gamma_sink][..., ts] = contract("cwx,swtbax->sabct", phase_x, step).reshape(3, 99, nt)              # sum over x = (w, x')
            step = contract("ay,swtzyxlk->swtzaxlk", phase_y, proton_src)                                   # sum over y: (s, w, t, z, a:3, x', l, k)
            step = contract("bz,swtzaxlk->swtbaxlk", phase_z, step)                                         # sum over z: (s, w, t, b:3, a:3, x', l, k)
            proton_Bdir[i_gamma_sink][..., ts] = contract("cwx,swtbaxlk->slkabct", phase_x, step).reshape(3, 4, 4, 99, nt)  # sum over x = (w, x')
            deviceSynchronize(); time_B[labels_B[6]] += perf_counter() - s
            del diquark, pion_site, pion_src, proton_site, proton_src, step, p1, p2, ph

    if i_pass > 0:      # pass 0 is the warm-up
        times_A.append(time_A)
        times_B.append(time_B)


#======== the orderings must give the same numbers ========
print("CHECK, largest |difference| / largest |A| (rounding: a few 1e-14 or smaller at the production sizes; a wrong ordering gives ~1):")
print(f"    pion,   B with the 99 phases          - A: {float(abs(pion_B99 - pion_A).max() / abs(pion_A).max()):.1e}")
print(f"    proton, B with the 99 phases          - A: {float(abs(proton_B99 - proton_A).max() / abs(proton_A).max()):.1e}")
print(f"    pion,   B one direction at a time     - A: {float(abs(pion_Bdir - pion_A).max() / abs(pion_A).max()):.1e}")
print(f"    proton, B one direction at a time     - A: {float(abs(proton_Bdir - proton_A).max() / abs(proton_A).max()):.1e}")


#======== the table: seconds per contraction section (one source smearing x one sink smearing, 3 sink gammas x 3 source gammas) ========
total_A     = np.median([sum(time_A.values()) for time_A in times_A])
total_B99   = np.median([sum(time_B.values()) - time_B[labels_B[6]] for time_B in times_B])
total_Bdir  = np.median([sum(time_B.values()) - time_B[labels_B[5]] for time_B in times_B])
print(f"SECONDS PER CONTRACTION SECTION, {L} x {L} x {L} x {Lt}, nt_chunk {nt_chunk}: every timed pass, then the median and its share of the total of A")
print("ORDERING A (production lines)")
for label in labels_A:
    passes = [time_A[label] for time_A in times_A]
    print(f"    {label:58s}" + "".join(f"{seconds:9.4f}" for seconds in passes) + f"   median {np.median(passes):8.4f}  {100 * np.median(passes) / total_A:5.1f} %")
print(f"    {'TOTAL of A':58s}" + "".join(f"{sum(time_A.values()):9.4f}" for time_A in times_A) + f"   median {total_A:8.4f}")
print("ORDERING B (reordered)")
for label in labels_B:
    passes = [time_B[label] for time_B in times_B]
    print(f"    {label:58s}" + "".join(f"{seconds:9.4f}" for seconds in passes) + f"   median {np.median(passes):8.4f}  {100 * np.median(passes) / total_A:5.1f} %")
print(f"    {'TOTAL of B with the 99 phases':58s}" + " " * 9 * len(times_B) + f"   median {total_B99:8.4f}   A / B = {total_A / total_B99:.2f}")
print(f"    {'TOTAL of B with the sums one direction at a time':58s}" + " " * 9 * len(times_B) + f"   median {total_Bdir:8.4f}   A / B = {total_A / total_Bdir:.2f}")
print("Compare the TOTAL of A with the production's CONTRACT ALL on Delta: 1.06 s (a09m310, 32 x 32 x 32 x 24, nt_chunk 4), 2.52 s (a06m310, 48 x 48 x 48 x 18, nt_chunk 1)")
if xp is not np:
    print(f"GPU memory held by cupy at the end (cached + in use: an upper bound of what this test needed): {xp.get_default_memory_pool().total_bytes() / 1e9:.1f} GB")
