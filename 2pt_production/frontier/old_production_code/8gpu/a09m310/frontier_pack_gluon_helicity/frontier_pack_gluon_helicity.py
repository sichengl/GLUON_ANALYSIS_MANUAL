#frontier_pack_gluon_helicity.py (2026-12-07): packs, for the gluon helicity PDF, the entries of the proton 2pt that the spin trace along the boost needs,
#from the Frontier stream-d runs of a09m310 in the z direction and in the x direction. One output file per direction. It imports no setup and no tools.
#
#WHAT IT PACKS: the forward case (q = 0, p_f = p_i = (0,0,pz), as seen from the boost direction) of the proton with open Dirac indices, M[dirac_sink, dirac_source].
#Only the entries where the spin matrix along the boost (Sigma = spin_matrix in RUNS) is not zero are kept, because the trace needs no others:
#    tr[Sigma M] = sum_kl Sigma[k,l] M[l,k] = sum_e spin_weights[e] * pt2[..., e, ...]        (e = the dirac_entry axis of the packed file)
#  z: Sigma = -i g1 g2 = diag(-1, 1, -1, 1)                       entries [sink, source] = 00 11 22 33
#  x: Sigma = -i g2 g3 = -1 at [0,1], [1,0], [2,3], [3,2]         entries [sink, source] = 01 10 23 32     (the x run keeps the lattice spin axes)
#Both in PyQUDA's DeGrand-Rossi basis (-1j * gamma.gamma(3) and -1j * gamma.gamma(6)). No projection and no sign is applied: the packed numbers are the
#numbers of the per-cfg files. Use: eq. (C10) of the gluon GPD projection paper, tr[i sigma_12 M] with sigma_12 = Sigma along the boost.
#
#--parity_projector (2026-12-07): keeps the 8 entries that the spin trace WITH the parity projector needs, forward tr[(1+g4)/2 Sigma M], backward -tr[(1-g4)/2 Sigma M]:
#  z: entries 00 02 11 13 20 22 31 33          x: entries 01 03 10 12 21 23 30 32          (they contain the 4 entries above)
#    forward:   tr[(1+g4)/2 Sigma M] = sum_e spin_weights_parity_forward[e]  * pt2_forward[..., e, ...]
#    backward: -tr[(1-g4)/2 Sigma M] = sum_e spin_weights_parity_backward[e] * pt2_backward[..., e, ...]
#  spin_weights is still there (zero at the 4 new entries), so tr[Sigma M] can be built from the same file. Still no projection applied: the packed numbers are
#  the entries themselves. The file name ends _proton_dirac<the 8 entries>.h5, so it does not replace the 4-entry file.
#
#THE PACKED FILE has the datasets and notes of the other packed 2pt files (package_2pt_byq.py, frontier_package_byq_opt.py), with
#    pt2_forward, pt2_backward (cfg, smear_sink, smear_source, gamma_sink, gamma_source, dirac_entry, t_src, pz, tsep)
#and three more datasets: dirac_entries (entry, 2) = [dirac_sink, dirac_source] of every entry, spin_weights (entry,), spin_matrix (4, 4);
#with --parity_projector also spin_weights_parity_forward (entry,) and spin_weights_parity_backward (entry,).
#
#FINISHED CFG: a cfg is packed only if all 12 per-cfg files (6 cases x pion, proton) are on disk under their final names (the main writes a file under
#its final name only when it is complete), its forward proton file has the layout of the first one (shape, smear_list, q_list, momentum_list), and the
#numbers are finite with no t_src all zero. Every cfg left out is printed with the reason.
#The z run has two folders: a cfg finished in the earlier folder (..._paired, arrays (shape, shape, frac, frac, gamma, gamma, ...), where smear i is shape i
#with frac i, so the blocks [a, b, a, b] are read) is read from there, the others from the current folder (..._smear, arrays (smear, smear, gamma, gamma, ...)).
#
#Run on Riker (CPU only), with riker/a09m310/riker_pack_gluon_helicity/riker_pack_gluon_helicity.sh; the arguments after the script name come here:
#    sbatch riker_pack_gluon_helicity.sh                                  both directions, every finished cfg, 4 entries
#    sbatch riker_pack_gluon_helicity.sh --direction z --ncfg 10          one direction, the first 10 finished cfgs
#    sbatch riker_pack_gluon_helicity.sh --parity_projector               both directions, the 8 entries for the trace with (1 +- g4)/2
import os
import re
import sys
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import h5py


#======== settings ========
orion = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production"
#RUNS[direction]: folders = [folder of the per-cfg files (the gevp_dir of the job), layout of its files], looked at in this order;
#                 name = start of the packed file name; spin_matrix = Sigma[k,l] along the boost, DeGrand-Rossi basis
RUNS = {
    "z": dict(folders=[[f"{orion}/final_production_3072src_8gcd_streamd/coulomb_rho4p5z2p25-rho1p5_frac0p8-0_paired_GEVP_sepq_3072src_phyp_fb_tsep20", "paired"],
                       [f"{orion}/final_production_3072src_8gcd_streamd/coulomb_rho4p5z2p25-rho1p5_frac0p8-0_smear_GEVP_sepq_3072src_phyp_fb_tsep20", "smear"]],
              name="2pt_a09m310_streamd_coulomb_rho4p5z2p25-rho1p5_frac0p8-0_smear_direction_z",      # same format as the x name (the per-cfg z files have no a09m310 and no direction)
              spin_matrix=[[-1, 0,  0, 0],
                           [ 0, 1,  0, 0],
                           [ 0, 0, -1, 0],
                           [ 0, 0,  0, 1]]),                          # -i g1 g2
    "x": dict(folders=[[f"{orion}/a09m310_final_production_3072src_8gcd_streamd_direction_x/"
                        "a09m310_streamd_coulomb_rho4p5z2p25-rho1p5_frac0p8-0_smear_direction_x_GEVP_sepq_3072src_phyp_fb_tsep20", "smear"]],
              name="2pt_a09m310_streamd_coulomb_rho4p5z2p25-rho1p5_frac0p8-0_smear_direction_x",
              spin_matrix=[[ 0, -1,  0,  0],
                           [-1,  0,  0,  0],
                           [ 0,  0,  0, -1],
                           [ 0,  0, -1,  0]]),                        # -i g2 g3
}
save_dir = f"{orion}/packed/a09m310_streamd_gluon_helicity_proton_dirac_entries"
smear_names = ["rho4p5z2p25", "rho1p5"]                              # one name per row of smear_list, as in the setups of both runs
n_workers = 16                                                        # worker processes reading cfgs in parallel (the main process writes)
all_cases = ["forward", "sym_0xi", "sym_non0xi", "asy_0xi", "asy_non0xi", "plain"]
pt2_names = ["pt2_forward", "pt2_backward"]
g4 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])     # gamma_4 of the DeGrand-Rossi basis, to check that the files are in that basis

parser = argparse.ArgumentParser()
parser.add_argument("--direction", nargs="+", default=["z", "x"], choices=["z", "x"], help="boost directions to pack (default: both)")
parser.add_argument("--ncfg", type=int, default=None, help="pack the first N finished cfgs (default: all finished cfgs)")
parser.add_argument("--parity_projector", action="store_true", help="keep the 8 entries of the spin trace with (1 +- g4)/2 (default: the 4 entries of tr[Sigma M])")
args = parser.parse_args()
assert args.ncfg is None or args.ncfg >= 1, f"--ncfg {args.ncfg}: give 1 or more"


def read_cfg(job):
    #run in a worker process: reads the forward proton file of one cfg and returns its source positions and the kept Dirac entries, or the reason it cannot be packed
    cfg, name, layout, entries, ref_shape, ref_smear_list, ref_momentum_list = job
    try:
        rows = {}
        with h5py.File(name, "r") as f:
            src = {key: np.array(f["pt2_forward"].attrs[key]) for key in ["t_src_list", "x_src_list", "y_src_list", "z_src_list"]}
            if layout == "paired":
                file_smear_list = np.hstack([f["shape_list"][:], f["mom_frac_list"][:][:, None]])       # (smear, 3): shape i [rho_T, rho_z] with frac i
            else:
                file_smear_list = f["smear_list"][:]                                                    # (smear, 3): rows [rho_T, rho_z, mom_frac]
            assert np.array_equal(file_smear_list, ref_smear_list), f"smear_list {file_smear_list.tolist()} differs"
            assert f["q_list"][:].tolist() == [[0, 0, 0]], f"q_list {f['q_list'][:].tolist()} is not [[0, 0, 0]]"
            assert np.array_equal(f["momentum_list"][:], ref_momentum_list), "momentum_list differs"
            n_smear = len(ref_smear_list)
            for pt2 in pt2_names:
                if layout == "paired":                                # on disk (shape, shape, frac, frac, g, g, dirac, dirac, t_src, q, pz, tsep)
                    M = np.array([[f[pt2][a, b, a, b] for b in range(n_smear)] for a in range(n_smear)])     # sink smearing a, source smearing b
                else:
                    M = f[pt2][()]
                M = M[..., 0, :, :]                                   # q index 0 -> (smear_snk, smear_src, g_snk, g_src, dirac_sink, dirac_source, t_src, pz, tsep)
                assert M.shape == ref_shape, f"{pt2} shape {M.shape}, not {ref_shape}"
                assert np.all(np.isfinite(M)), f"{pt2}: numbers that are not finite"
                zero_t = [it for it in range(M.shape[-3]) if not np.any(M[..., it, :, :])]
                assert not zero_t, f"{pt2}: t_src index {zero_t} all zero"
                rows[pt2] = np.stack([M[:, :, :, :, l, k] for l, k in entries], axis=4)     # (smear_snk, smear_src, g_snk, g_src, entry, t_src, pz, tsep): M[l,k] of every entry
        return cfg, src, rows, None
    except Exception as err:
        return cfg, None, None, f"{type(err).__name__}: {err}"


os.makedirs(save_dir, exist_ok=True)
for direction in args.direction:
    run = RUNS[direction]
    spin_matrix = np.array(run["spin_matrix"], dtype=complex)                               # (4, 4): Sigma[k,l]
    parity_spin_forward = (np.eye(4) + g4) / 2 @ spin_matrix                                # (4, 4): (1 + g4)/2 Sigma, the trace matrix of pt2_forward
    parity_spin_backward = -(np.eye(4) - g4) / 2 @ spin_matrix                              # (4, 4): -(1 - g4)/2 Sigma, the trace matrix of pt2_backward
    needed = parity_spin_forward if args.parity_projector else spin_matrix                  # (4, 4): the entries kept are those where this matrix is not zero
    entries = [[l, k] for l in range(4) for k in range(4) if needed[k, l] != 0]             # (entry, 2): [dirac_sink, dirac_source] of every M[l,k] the trace needs
    spin_weights = np.array([spin_matrix[k, l] for l, k in entries])                        # (entry,): Sigma[k,l] of every entry (0 at the entries only the projector needs)
    spin_weights_parity_forward = np.array([parity_spin_forward[k, l] for l, k in entries])       # (entry,): [(1 + g4)/2 Sigma][k,l] of every entry
    spin_weights_parity_backward = np.array([parity_spin_backward[k, l] for l, k in entries])     # (entry,): [-(1 - g4)/2 Sigma][k,l] of every entry
    if args.parity_projector:
        assert all(parity_spin_backward[k, l] == 0 for l in range(4) for k in range(4) if [l, k] not in entries), "the backward trace needs entries that are not kept"
    entry_tag = "-".join(f"{l}{k}" for l, k in entries)                                     # 00-11-22-33 or 01-10-23-32 (8 entries with --parity_projector), in the file name
    print(f"======== direction {direction}: Dirac entries [sink, source] = {entries}, spin weights {spin_weights.real.tolist()} ========")
    if args.parity_projector:
        print(f"--parity_projector: weights of tr[(1+g4)/2 Sigma M] (forward) {spin_weights_parity_forward.real.tolist()}, "
              f"of -tr[(1-g4)/2 Sigma M] (backward) {spin_weights_parity_backward.real.tolist()}")

    #smear_tag, number of sources and tsep_max from the folder names: the job script builds them as <tag>_GEVP_sepq_<n_src>src_phyp_fb_tsep<tsep_max>
    tag_of = {}
    for folder, layout in run["folders"]:
        match = re.fullmatch(r"(.+)_GEVP_sepq_(\d+)src_phyp_fb_tsep(\d+)", os.path.basename(folder))
        assert match, f"{folder}: the folder name is not <smear_tag>_GEVP_sepq_<n_src>src_phyp_fb_tsep<tsep_max>"
        tag_of[folder], n_src, tsep_max = match.group(1), int(match.group(2)), int(match.group(3))

    def h5_name(folder, case, particle, cfg):
        #a per-cfg file, named as h5_name of the main
        return f"{folder}/cfg{cfg}/{particle}_{tag_of[folder]}_GEVP_sepq_{case}_phyp_fb_tsep{tsep_max}_cfg{cfg}.h5"

    #finished cfgs: all 12 files on disk, in the first folder of the run that has them
    cfg_file, cfg_layout = {}, {}                                     # cfg -> its forward proton file, the layout of that file
    cfg_folders = sorted({int(n[3:]) for folder, layout in run["folders"] if os.path.isdir(folder) for n in os.listdir(folder) if re.fullmatch(r"cfg\d+", n)})
    for cfg in cfg_folders:
        for folder, layout in run["folders"]:
            if cfg not in cfg_file and all(os.path.exists(h5_name(folder, case, particle, cfg)) for case in all_cases for particle in ["pion", "proton"]):
                cfg_file[cfg], cfg_layout[cfg] = h5_name(folder, "forward", "proton", cfg), layout
    finished = sorted(cfg_file)
    for folder, layout in run["folders"]:
        print(f"{sum(cfg_file[cfg].startswith(folder + '/') for cfg in finished)} cfgs finished in {folder}")
    print(f"{len(cfg_folders)} cfg folders, {len(finished)} finished; not finished: {[cfg for cfg in cfg_folders if cfg not in cfg_file]}")
    assert finished, "no cfg to pack"
    if args.ncfg is not None:
        print(f"--ncfg {args.ncfg}: packing the first {min(args.ncfg, len(finished))} finished cfgs")
        finished = finished[:args.ncfg]

    #layout, momenta and notes from one finished cfg (one of the current layout if there is one: its notes are the current ones)
    ref_cfg = next((cfg for cfg in finished if cfg_layout[cfg] == "smear"), finished[0])
    with h5py.File(cfg_file[ref_cfg], "r") as f:
        ref_attrs = dict(f["pt2_forward"].attrs)
        parity_p = f["parity_p"][:]                                   # (4, 4): (1 + gamma4) / 2
        parity_m = f["parity_m"][:]                                   # (4, 4): (1 - gamma4) / 2
        momentum_list = f["momentum_list"][:]                         # (q = 1, pz, 3): p_f of every pz
        shape = f["pt2_forward"].shape                                # (..., smear, smear, g, g, dirac, dirac, t_src, q, pz, tsep): the last 10 axes are the same in both layouts
        if cfg_layout[ref_cfg] == "paired":
            smear_list = np.hstack([f["shape_list"][:], f["mom_frac_list"][:][:, None]])
        else:
            smear_list = f["smear_list"][:]                           # (smear, 3): rows [rho_T, rho_z, mom_frac]
    ref_shape = shape[-10:-3] + shape[-2:]                            # (smear_snk, smear_src, g_snk, g_src, dirac_sink, dirac_source, t_src, pz, tsep)
    assert np.array_equal(parity_p, (np.eye(4) + g4) / 2), f"parity_p of cfg {ref_cfg} is not (1 + g4)/2 of the DeGrand-Rossi basis: the spin matrices of RUNS do not apply"
    assert len(smear_names) == len(smear_list), f"smear_names {smear_names}, but {len(smear_list)} smearings in the files"
    pf = momentum_list[0]                                             # (pz, 3): p_f = p_i = (0,0,pz), labels as seen from the boost direction
    assert np.all(pf[:, :2] == 0), f"forward momenta {pf.tolist()} are not (0,0,pz)"

    #read the cfgs in parallel; the main process writes them in cfg order. The workers are forked copies of this process, started by map
    #before the output file is opened; map returns the results in the order of finished
    jobs = [(cfg, cfg_file[cfg], cfg_layout[cfg], entries, ref_shape, smear_list, momentum_list) for cfg in finished]
    pool = ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context("fork"))
    results = pool.map(read_cfg, jobs)
    tmp_name = f"{save_dir}/.frontier_pack_gluon_helicity_{os.getpid()}_{direction}.h5.tmp"      # renamed when complete
    out = h5py.File(tmp_name, "w")
    dsets, cfg_pack, src_rows, not_packed = {}, [], [], {}
    try:
        for cfg, src, rows, problem in results:
            if problem is not None:
                not_packed[cfg] = problem
                print(f"cfg {cfg} left out: {problem}", flush=True)
                continue
            for pt2 in pt2_names:
                if pt2 not in dsets:                                  # made at the first packed cfg, one row more per cfg
                    dsets[pt2] = out.create_dataset(pt2, shape=(0,) + rows[pt2].shape, maxshape=(None,) + rows[pt2].shape, chunks=(1,) + rows[pt2].shape, dtype="<c16")
                dsets[pt2].resize(len(cfg_pack) + 1, axis=0)
                dsets[pt2][len(cfg_pack)] = rows[pt2]                 # (smear_sink, smear_source, gamma_sink, gamma_source, dirac_entry, t_src, pz, tsep)
            cfg_pack.append(cfg)
            src_rows.append(src)
            print("packed cfg", cfg, flush=True)
    finally:
        pool.shutdown(cancel_futures=True)                            # on an error, the cfgs no worker has started are dropped instead of read
    assert cfg_pack, f"no cfg packed: {not_packed}"
    n_cfg = len(cfg_pack)

    #datasets and notes, then the final name
    out.create_dataset("cfg_list", data=np.array(cfg_pack))
    out.create_dataset("source_layout", data=np.array([cfg_layout[cfg] for cfg in cfg_pack], dtype=h5py.string_dtype()))     # the layout of the per-cfg file of every cfg
    for key in ["t_src_list", "x_src_list", "y_src_list", "z_src_list"]:
        out.create_dataset(key, data=np.array([src[key] for src in src_rows]))
    out.create_dataset("q", data=np.array([0, 0, 0]))
    out.create_dataset("pf_list", data=pf)                            # (pz, 3): p_f
    out.create_dataset("pi_list", data=pf)                            # (pz, 3): p_i = p_f at q = 0
    out.create_dataset("momentum_list", data=pf)                      # (pz, 3): sink momentum of the 2pt in this file
    out.create_dataset("pz_list", data=pf[:, 2])                      # (pz,)
    out.create_dataset("smear_list", data=smear_list)                 # (smear, 3): rows [rho_T, rho_z, mom_frac], checked against every per-cfg file
    out.create_dataset("smear_names", data=np.array(smear_names, dtype=h5py.string_dtype()))
    out.create_dataset("parity_p", data=parity_p)
    out.create_dataset("parity_m", data=parity_m)
    out.create_dataset("dirac_entries", data=np.array(entries))       # (entry, 2): [dirac_sink, dirac_source] of every entry of the dirac_entry axis
    out.create_dataset("spin_weights", data=spin_weights)             # (entry,): spin_matrix[dirac_source, dirac_sink] of every entry
    out.create_dataset("spin_matrix", data=spin_matrix)               # (4, 4): Sigma[k,l] along the boost
    if args.parity_projector:
        out.create_dataset("spin_weights_parity_forward", data=spin_weights_parity_forward)       # (entry,): [parity_p spin_matrix][dirac_source, dirac_sink] of every entry
        out.create_dataset("spin_weights_parity_backward", data=spin_weights_parity_backward)     # (entry,): [-parity_m spin_matrix][dirac_source, dirac_sink] of every entry
    for key in ["gamma_list", "smearing", "gauge_fixing", "momentum_convention", "momentum_transfer", "spatial_sources", "time_index", "diquark", "propagator",
                "boost_direction_note"]:
        if key in ref_attrs:                                          # notes of the per-cfg file of cfg ref_cfg, copied as they are
            out.attrs[key] = ref_attrs[key]
    out.attrs["smear_list"] = smear_list
    out.attrs["boost_direction"] = direction
    out.attrs["frame"] = "forward"
    out.attrs["role"] = "C3input"
    out.attrs["kinematic_case"] = "forward"
    out.attrs["kinematics"] = ("forward: q = 0, p_f = p_i = (0,0,pz), pz = pz_list[iz], labels as seen from the boost direction. The 3pt input, to be contracted "
                               "with the FF of q = 0 and the same boost direction; at q = 0 it is also the 2pt of the ratio.")
    out.attrs["dim_pt2"] = "cfg, smear_sink, smear_source, gamma_sink, gamma_source, dirac_entry, t_src, pz, tsep"
    out.attrs["projection"] = ("NOT projected, and only some entries of the open Dirac matrix M[l,k] (l = dirac_sink, k = dirac_source) are kept: entry e of the "
                               "dirac_entry axis is M[l,k] with [l, k] = dirac_entries[e]. They are the entries where spin_matrix (the spin matrix along the boost, "
                               f"direction {direction}, DeGrand-Rossi basis) is not zero, so tr[spin_matrix M] = sum_kl spin_matrix[k,l] M[l,k] = "
                               "sum_e spin_weights[e] * pt2[..., e, ...]. Any other trace sum_kl Gamma[k,l] M[l,k] can be built only if Gamma is zero at every entry "
                               "that is not kept. Note of the open matrix: " + ref_attrs["how_to_project"])
    if args.parity_projector:
        out.attrs["projection"] = ("NOT projected, and only some entries of the open Dirac matrix M[l,k] (l = dirac_sink, k = dirac_source) are kept: entry e of the "
                                   "dirac_entry axis is M[l,k] with [l, k] = dirac_entries[e]. They are the entries that the spin trace with the parity projector needs "
                                   f"(spin_matrix = the spin matrix along the boost, direction {direction}, DeGrand-Rossi basis; parity_p = (1+g4)/2, parity_m = (1-g4)/2): "
                                   "forward tr[parity_p spin_matrix M] = sum_e spin_weights_parity_forward[e] * pt2_forward[..., e, ...], "
                                   "backward -tr[parity_m spin_matrix M] = sum_e spin_weights_parity_backward[e] * pt2_backward[..., e, ...]; "
                                   "without the projector tr[spin_matrix M] = sum_e spin_weights[e] * pt2[..., e, ...] (spin_weights is zero at the entries only the "
                                   "projector needs). Any other trace sum_kl Gamma[k,l] M[l,k] can be built only if Gamma is zero at every entry that is not kept. "
                                   "Note of the open matrix: " + ref_attrs["how_to_project"])
    out.attrs["source_files"] = "; ".join(f"{folder} for the cfgs with source_layout {layout}" for folder, layout in run["folders"])
    out.attrs["notes_from_cfg"] = ref_cfg
    out.attrs["packed_by"] = "frontier_pack_gluon_helicity.py " + " ".join(sys.argv[1:])
    out.close()
    final = f"{save_dir}/{run['name']}_GEVP_forward_q0_0_0_C3input_fb_tsep{tsep_max}_{n_src}src_ncfg{n_cfg}_proton_dirac{entry_tag}.h5"
    os.replace(tmp_name, final)
    print(f"packed {n_cfg} cfgs: {cfg_pack}")
    if not_packed:
        print(f"not packed ({len(not_packed)}): " + "; ".join(f"cfg {cfg}: {why}" for cfg, why in sorted(not_packed.items())))
    print("saved", final)
