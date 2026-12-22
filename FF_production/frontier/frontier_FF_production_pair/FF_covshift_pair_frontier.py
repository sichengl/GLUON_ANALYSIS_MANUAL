#Gluon operator F_munu(x) W F_rhosigma(x - w) for the pair-layout 2pt, for every ensemble and stream of the setup file, on Frontier. Every q of the
#2pt pairs (133 q, one list) is Fourier transformed with exp(+i 2pi/Ls q.x), q in labels as seen from the boost direction. Usage:
#    python3 -m mpi4py FF_covshift_pair_frontier.py --ensemble a09m310 --stream e --smear hyp --boost_direction z --icfg 0 --n 1
#Job script: FF_covshift_pair_frontier.sh. Ensembles, streams, MPI grids, folders and file names: setup_FF_pair_frontier.py.
#The gauge input is a Coulomb-gauge-fixed file of gauge_<stream>_coulomb: gauge_format of the setup chooses the one fixed with GLU (nersc) or with
#PyQUDA (milc). The operator is gauge invariant: both, and the raw file, give the same numbers up to the rounding of the files.
#
#--smear hyp : 16 levels, level i = i HYP steps (0.75, 0.6, 0.3, all four directions); Wilson-line lengths 0..15   (the hyp file)
#--smear flow: 41 levels, level i = i x 10 Wilson-flow steps of 0.01, so flow time 0.1 i; Wilson-line lengths 0..9 (the flow file)
#Level 0 is the unsmeared field in both. The levels and lengths that are saved: level_list and w_list of the setup.
#
#--boost_direction x, y or z: the lattice axis of the Wilson line. Every place that depends on it is an "if boost_direction ==" in this file:
#    1. the momentum lists used for the phases        2. the link of the Wilson line
#    3. the order of the six F components             4. the shift by one site
#The labels in the file are written as seen from the boost direction: "z" is the boost axis and x, y are the two axes across it.
#    boost_direction x: (x, y, z) of the labels = lattice (y, z, x)      a q label (a, b, c) is lattice q = (c, a, b)
#    boost_direction y: (x, y, z) of the labels = lattice (z, x, y)      a q label (a, b, c) is lattice q = (b, c, a)
#So munu = xy, yz, xz, xt, yt, zt is
#    boost_direction x: lattice  F_yz, -F_xz, -F_xy, F_yt, F_zt, F_xt     (F_zx = -F_xz, F_yx = -F_xy)
#    boost_direction y: lattice -F_xz,  F_xy, -F_yz, F_zt, F_xt, F_yt
#and an x or y file is used in the analysis exactly like a z file.

#use loop function to construct the clovers and then get Fmunu
#gauge.loop takes in four sets of list of loops, and four parameters
#it calculates the product of each set of list of loops, sum them with the parameter
#then it replaces the four gauge links at each site with the four products, which are sum of one of the four list of loops, which are sumed with the parameter
#Note the fourth component of Qij and Qi4 are not used
#modified to start with sep=0 for wilson line

#==========================
#For direction, xyzt
#For data structure (index), tzyx
#==========================

#This version of FF projects Fmunu to traceless part and saves the imaginary part
from pyquda_utils import core, io, phase
from pyquda_utils.core import X, Y, Z, T
import cupy as cp
from opt_einsum import contract
from pyquda_utils.core import LatticeGauge
import h5py
import numpy as np
import argparse
import os
import sys, traceback
from mpi4py import MPI
from cupy.cuda.runtime import deviceSynchronize
from time import perf_counter
from setup_FF_pair_frontier import ensembles, cfg_list, fixed_file, FF_folder, FF_file, quda_resource_path, gauge_format, level_list, w_list

#STOP ON ERROR: an uncaught error on any rank prints its traceback and kills all ranks of this run at once, so the run ends as failed instead of
#hanging until walltime (as in the 2pt production)
def abort_on_error(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.stderr.flush()
    MPI.COMM_WORLD.Abort(1)
sys.excepthook = abort_on_error

parser = argparse.ArgumentParser()
parser.add_argument("--ensemble", type=str, required=True, choices=list(ensembles))   # a09m310, a06m310 or a04m310
parser.add_argument("--stream", type=str, required=True)                              # a stream of the ensemble in the setup file
parser.add_argument("--icfg", type=int, required=True)                                # starting position in cfg_list(ensemble, stream)
parser.add_argument("--n", type=int, required=True)                                   # number of cfgs of this run
parser.add_argument("--smear", type=str, required=True, choices=["hyp", "flow"])      # HYP smearing or Wilson flow
parser.add_argument("--boost_direction", type=str, required=True, choices=["x", "y", "z"])  # lattice axis of the Wilson line
args = parser.parse_args()
boost_direction = args.boost_direction
ensemble = args.ensemble
stream = args.stream
info = ensembles[ensemble]
if stream not in info["streams"]:
    parser.error(f"{ensemble} has the streams {list(info['streams'])}, not {stream}")


if boost_direction == "z":
    boost_direction_note = "Wilson line along negative lattice z; all labels are lattice labels"
if boost_direction == "x":
    boost_direction_note = ("Wilson line along negative lattice x. Labels are written as seen from the boost direction: (x, y, z) of the labels = lattice (y, z, x). "
                      "A q label (a, b, c) is lattice q = (c, a, b); munu = xy, yz, xz, xt, yt, zt is lattice F_yz, -F_xz, -F_xy, F_yt, F_zt, F_xt")
if boost_direction == "y":
    boost_direction_note = ("Wilson line along negative lattice y. Labels are written as seen from the boost direction: (x, y, z) of the labels = lattice (z, x, y). "
                      "A q label (a, b, c) is lattice q = (b, c, a); munu = xy, yz, xz, xt, yt, zt is lattice -F_xz, F_xy, -F_yz, F_zt, F_xt, F_yt")


#======== run parameters ========
core.init(info["grid_size"], resource_path=quda_resource_path(ensemble))
latt_info = core.LatticeInfo([info["GLs"], info["GLs"], info["GLs"], info["GLt"]])
rank = latt_info.mpi_rank
comm = latt_info.mpi_comm
assert latt_info.size[3] % 2 == 0, "the local time extent must be even: the even-odd index below uses the local t"

#the cfgs of this run: positions icfg .. icfg + n - 1 of the stream, without those already done and those whose gauge is not fixed yet
#rank 0 looks at the disk, so that every rank has the same list
measurement_list = None
if rank == 0:
    os.makedirs(FF_folder(ensemble, stream, boost_direction), exist_ok=True)
    measurement_list = []
    for cfg in cfg_list(ensemble, stream)[args.icfg:args.icfg + args.n]:
        if os.path.exists(FF_file(ensemble, stream, args.smear, boost_direction, cfg)):
            print(f"SKIP CFG #{cfg}: its FF file exists", flush=True)
        elif not os.path.exists(fixed_file(ensemble, stream, cfg)):
            print(f"SKIP CFG #{cfg}: no gauge-fixed file {fixed_file(ensemble, stream, cfg)}", flush=True)
        else:
            measurement_list.append(cfg)
measurement_list = comm.bcast(measurement_list, root=0)
core.getLogger().info(f"{ensemble} stream {stream}, {args.smear}, direction {boost_direction}, icfg {args.icfg}, n {args.n}: cfgs {measurement_list}")
src_list = list(range(0,6))
sink_list = list(range(0,6))

#smearing: the levels and Wilson-line lengths of the setup
smear_list = level_list[args.smear]              # hyp: level i = i HYP steps; flow: level i = flow time i * flow_steps * flow_eps = 0.1 i
wilson_line_list = w_list[args.smear]
if args.smear == "flow":
    flow_steps = 10                              # Wilson-flow steps between two levels
    flow_eps = 0.01                              # size of one step

q_phase_sign = 1
#every q = p_f - p_i of the pair-layout 2pt (133 q; pion -t <= 3 GeV^2), in units of 2pi/L, labels as seen from the boost direction; q = 0 first
qlist = []
for qz in [0, 1, -1, 2, -2]:                    # |qx|, |qy| <= 2 at qz = 0, +-1, +-2: asy and swapped asy, sym and equal energy with small q_T
    for qx in [0, 1, -1, 2, -2]:
        for qy in [0, 1, -1, 2, -2]:
            qlist.append([qx, qy, qz])
for qx, qy in [(3, 1), (3, -1), (-3, 1), (-3, -1), (1, 3), (1, -3), (-1, 3), (-1, -3)]:
    qlist.append([qx, qy, 0])                   # equal energy with q_T^2 = 10
fourier_qlist = []
for q in qlist:
    fourier_qlist.append([q_phase_sign * q[0], q_phase_sign * q[1], q_phase_sign * q[2]])
#1. DIRECTION: the q list above holds labels, written for the boost direction z. The phases need the lattice q
if boost_direction == "x":
    fourier_qlist = [[c, a, b] for a, b, c in fourier_qlist]
if boost_direction == "y":
    fourier_qlist = [[b, c, a] for a, b, c in fourier_qlist]

#the phases of every q and the container of one cfg
q_phase = phase.MomentumPhase(latt_info).getPhases(fourier_qlist)      # (q, eo, t, z, y, x/2)
corr = cp.zeros((1,len(src_list),len(sink_list),len(smear_list), len(wilson_line_list),len(qlist),latt_info.Lt), "<c16")
site = ["eo", "t", "z", "y", "x"]      # index names of a lattice site: even-odd half, local t, z, y, x (x halved)
#used only for boost_direction x: the sites whose x - 1 neighbour is stored one place lower along the last (halved x) index
Lx, Ly, Lz, Lt = latt_info.size
parity, t, z, y = cp.indices((2, Lt, Lz, Ly))
x_lower = ((parity + t + z + y) % 2 == 0).reshape(2, Lt, Lz, Ly, 1, 1, 1)

for cfg in measurement_list:
    time_cfg = perf_counter()
    gauge_file = fixed_file(ensemble, stream, cfg)
    if gauge_format == "nersc":
        gauge = io.readNERSCGauge(gauge_file, checksum=True, link_trace=True, plaquette=False)
    if gauge_format == "milc":
        gauge = io.readMILCGauge(gauge_file, checksum=True, reunitarize_sigma=1e-6)
    core.getLogger().info(f"READ GAUGE #{cfg} ({gauge_format}): {gauge_file}")
    corr[:] = 0
    level = 0                                    # the smearing level of gauge
    for i_smear, smear in enumerate(smear_list):

        s = perf_counter()
        while level < smear:                     # one level at a time, also over levels that are not saved
            if args.smear == "hyp":
                gauge.hypSmear(1, 0.75, 0.6, 0.3, -1,True,True)
            if args.smear == "flow":
                gauge.wilsonFlow(flow_steps, flow_eps)
            level += 1
        core.getLogger().info(f"{args.smear} level {smear} #{cfg}: {perf_counter() - s} secs")

        s = perf_counter()
        Qij = gauge.loop(
            [
                [[X, Y, -X, -Y], [Y, -X, -Y, X], [-X, -Y, X, Y], [-Y, X, Y, -X]],
                [[Y, Z, -Y, -Z], [Z, -Y, -Z, Y], [-Y, -Z, Y, Z], [-Z, Y, Z, -Y]],
                [[X, Z, -X, -Z], [Z, -X, -Z, X], [-X, -Z, X, Z], [-Z, X, Z, -X]],
                [[T, -T, T, -T], [T, -T, T, -T], [T, -T, T, -T], [T, -T, T, -T]],
            ],
            [ 1 , 1 , 1 , 1 ],
        )

        Qi4 = gauge.loop(
            [
                [[X, T, -X, -T], [T, -X, -T, X], [-X, -T, X, T], [-T, X, T, -X]],
                [[Y, T, -Y, -T], [T, -Y, -T, Y], [-Y, -T, Y, T], [-T, Y, T, -Y]],
                [[Z, T, -Z, -T], [T, -Z, -T, Z], [-Z, -T, Z, T], [-T, Z, T, -Z]],
                [[T, -T, T, -T], [T, -T, T, -T], [T, -T, T, -T], [T, -T, T, -T]],
            ],
            [ 1 , 1 , 1 , 1 ],
        )

        Qij_dagger = LatticeGauge(latt_info)
        Qi4_dagger = LatticeGauge(latt_info)
        Qij_dagger.data[:] = Qij.data.conj().swapaxes(-1,-2)
        Qi4_dagger.data[:] = Qi4.data.conj().swapaxes(-1,-2)
        Fij = -1j / 8 * ( Qij - Qij_dagger )
        Fi4 = -1j / 8 * ( Qi4 - Qi4_dagger )

        # Project to traceless color matrix: F -> F - Tr(F)/3 * I
        eye3 = cp.eye(3, dtype=Fij.data.dtype)
        tr_Fij = cp.trace(Fij.data, axis1=-2, axis2=-1) / 3.0
        tr_Fi4 = cp.trace(Fi4.data, axis1=-2, axis2=-1) / 3.0

        Fij_norm2 = cp.vdot(Fij.data.ravel(), Fij.data.ravel()).real
        Fi4_norm2 = cp.vdot(Fi4.data.ravel(), Fi4.data.ravel()).real
        Fij_trace_norm2 = 3.0 * cp.vdot(tr_Fij.ravel(), tr_Fij.ravel()).real
        Fi4_trace_norm2 = 3.0 * cp.vdot(tr_Fi4.ravel(), tr_Fi4.ravel()).real
        trace_ratio_Fij = cp.sqrt(Fij_trace_norm2 / (Fij_norm2 + 1e-300)).get().item()
        trace_ratio_Fi4 = cp.sqrt(Fi4_trace_norm2 / (Fi4_norm2 + 1e-300)).get().item()
        trace_ratio_all = cp.sqrt(
            (Fij_trace_norm2 + Fi4_trace_norm2) / (Fij_norm2 + Fi4_norm2 + 1e-300)
        ).get().item()
        core.getLogger().info(
            f"TRACE IMPACT (rank 0) #{cfg} {args.smear} level {smear}: "
            f"Fij={trace_ratio_Fij:.6e}, Fi4={trace_ratio_Fi4:.6e}, all={trace_ratio_all:.6e}"
        )

        Fij.data[:] = Fij.data - tr_Fij[..., None, None] * eye3
        Fi4.data[:] = Fi4.data - tr_Fi4[..., None, None] * eye3
        core.getLogger().info(f"Fij_trace_norm2={Fij_trace_norm2}")
        core.getLogger().info(f"Fi4_trace_norm2={Fi4_trace_norm2}")
        #2. DIRECTION: the link along the Wilson line (gauge.data[0], [1], [2] = x, y, z links)
        if boost_direction == "x":
            gauge_local = cp.asarray(gauge.data[0,:])
        if boost_direction == "y":
            gauge_local = cp.asarray(gauge.data[1,:])
        if boost_direction == "z":
            gauge_local = cp.asarray(gauge.data[2,:])
        gauge_local_conj = gauge_local.conj().swapaxes(-1,-2)

        Fxy, Fyz, Fxz = cp.asarray(Fij.data[0,:]), cp.asarray(Fij.data[1,:]), cp.asarray(Fij.data[2,:])      # lattice components
        Fxt, Fyt, Fzt = cp.asarray(Fi4.data[0,:]), cp.asarray(Fi4.data[1,:]), cp.asarray(Fi4.data[2,:])
        #3. DIRECTION: the six components in the order xy, yz, xz, xt, yt, zt as seen from the boost direction
        if boost_direction == "z":
            Fmunu = [ Fxy,  Fyz,  Fxz, Fxt, Fyt, Fzt]
        if boost_direction == "x":                          # (x, y, z) of the labels = lattice (y, z, x)
            Fmunu = [ Fyz, -Fxz, -Fxy, Fyt, Fzt, Fxt]
        if boost_direction == "y":                          # (x, y, z) of the labels = lattice (z, x, y)
            Fmunu = [-Fxz,  Fxy, -Fyz, Fzt, Fxt, Fyt]

        Fmunu_shift = [arr.copy() for arr in Fmunu]

        core.getLogger().info(f"BEFORE SHIFT #{cfg}: {perf_counter() - s} secs")

        s = perf_counter()
        for i_W, WL_indices in enumerate(wilson_line_list):

            #for wilson line with zero length skip shifting
            #4. DIRECTION: new(x) = U^dag(x - mu) F(x - mu) U(x - mu). Arrays are [parity, t, z, y, x//2, color, color]. A step of one site always
            #changes the parity ([::-1]). Along z or y it is then a roll along that axis. Along x the last index is x//2, so only half of the
            #sites move by one place (x_lower); the other half stay at the same place
            if i_W != 0:
                if boost_direction == "z":
                    Fmunu_shift = [cp.roll((gauge_local_conj @ arr @ gauge_local)[::-1], shift=1, axis=2)for arr in Fmunu_shift]
                if boost_direction == "y":
                    Fmunu_shift = [cp.roll((gauge_local_conj @ arr @ gauge_local)[::-1], shift=1, axis=3)for arr in Fmunu_shift]
                if boost_direction == "x":
                    Fmunu_shift = [(gauge_local_conj @ arr @ gauge_local)[::-1] for arr in Fmunu_shift]
                    Fmunu_shift = [cp.where(x_lower, cp.roll(arr, shift=1, axis=4), arr) for arr in Fmunu_shift]

            for i_src, src in enumerate(src_list):
                for i_sink, sink in enumerate(sink_list):

                    #sum over the sites of exp(+i q.x) Tr[F_src(x) F_sink shifted along the Wilson line], for every q and t
                    corr[0,i_src,i_sink,i_smear,i_W] += contract(q_phase,             ["q"] + site,
                                                                     Fmunu[i_src],        site + ["color_a", "color_b"],
                                                                     Fmunu_shift[i_sink], site + ["color_b", "color_a"],
                                                                     ["q", "t"])
        core.getLogger().info(f"SHIFT #{cfg}: {perf_counter() - s} secs")

        #free this level's GPU arrays before the next HYP or flow step: QUDA allocates its own GPU memory and cannot use what cupy holds
        del Qij, Qi4, Qij_dagger, Qi4_dagger, Fij, Fi4, tr_Fij, tr_Fi4, Fxy, Fyz, Fxz, Fxt, Fyt, Fzt, Fmunu, Fmunu_shift, gauge_local, gauge_local_conj
        cp.get_default_memory_pool().free_all_blocks()


    deviceSynchronize()
    corr_imag_ratio = cp.sqrt(cp.vdot(corr.imag.ravel(), corr.imag.ravel()).real / (cp.vdot(corr.real.ravel(), corr.real.ravel()).real + 1e-300)).get().item()
    core.getLogger().info(f"LOCAL FF IMAG IMPACT (rank 0) #{cfg}: {corr_imag_ratio:.6e}")

    corr_tmp = core.gatherLattice(corr.get(), [6, -1, -1, -1])

    if rank == 0:

        ratio_all = np.linalg.norm(corr_tmp.imag) / (np.linalg.norm(corr_tmp.real) + 1e-300)
        ratio_q0 = np.linalg.norm(corr_tmp[..., 0, :].imag) / (np.linalg.norm(corr_tmp[..., 0, :].real) + 1e-300)          # q = 0 is the first q
        ratio_qnz = np.linalg.norm(corr_tmp[..., 1:, :].imag) / (np.linalg.norm(corr_tmp[..., 1:, :].real) + 1e-300)
        print(f"GLOBAL FF IMAG IMPACT cfg{cfg}: all={ratio_all:.6e}, q0={ratio_q0:.6e}, q_nonzero={ratio_qnz:.6e}")

        #the ensemble, the stream, the smearing and the direction are in the file name. Written as .tmp and renamed when complete
        filename = FF_file(ensemble, stream, args.smear, boost_direction, cfg)

        with h5py.File(f"{filename}.tmp", 'w') as f:
            corr_data = f.create_dataset('corr', data=corr_tmp)
            f.create_dataset('qlist', data=np.asarray(qlist, dtype=np.int64))
            f.create_dataset('smear_indices', data=np.asarray(smear_list, dtype=np.int64))
            f.create_dataset('wilson_line_list', data=np.asarray(wilson_line_list, dtype=np.int64))
            for data in [corr_data]:
                data.attrs["dim_spec"] = f"cfg, munu, rhosig, {args.smear}, wilson_list, mom, t"
                data.attrs['smear'] = args.smear
                data.attrs['boost_direction'] = boost_direction
                data.attrs['boost_direction_note'] = boost_direction_note
                data.attrs['number_of_smears'] = smear_list
                data.attrs['wilson_line_list'] = wilson_line_list
                data.attrs['config_list'] = [cfg]
                if args.smear == "hyp":
                    data.attrs['hyp_alpha'] = [0.75, 0.6, 0.3]
                    data.attrs['hyp_dir_ignore'] = -1
                if args.smear == "flow":
                    data.attrs['number_of_steps_each_cycle'] = flow_steps
                    data.attrs['size_of_each_step'] = flow_eps
            f.attrs['ensemble'] = ensemble
            f.attrs['stream'] = stream
            f.attrs['gauge_file'] = gauge_file
            f.attrs['smear'] = args.smear
            f.attrs['boost_direction'] = boost_direction
            f.attrs['boost_direction_note'] = boost_direction_note
            f.attrs['q_phase_sign'] = q_phase_sign
            f.attrs['momentum_phase'] = 'exp(+i q_phase_sign q_code dot x)'
            f.attrs['momentum_transfer'] = ('with the pair-layout 2pt of the same q and boost direction (source weight exp(-i 2pi/Ls q.x_src)) '
                                            'the 3pt has P_f = P_i + q')
            f.attrs['bilocal_direction'] = f'negative {boost_direction} of the lattice (z of the labels); endpoints x and x-z before centering phase'
        os.replace(f"{filename}.tmp", filename)
        print(f"SAVED {filename}", flush=True)
    comm.Barrier()
    core.getLogger().info(f"DONE CFG #{cfg}: {perf_counter() - time_cfg:.1f} secs")
core.getLogger().info("ALL CFGS OF THIS RUN DONE")
