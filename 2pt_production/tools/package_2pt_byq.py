#package_2pt_byq.py (written 2026-12-03): ONE packer for the 2pt runs of a04m310, a06m310 and a09m310 on Delta and Frontier.
#It is delta_package_byq_opt_a09m310_streame.py (= frontier_package_byq_opt_a09m310_stream{d,e}.py apart from paths) with these changes:
#  - the runs are stored in RUNS below (folder of the per-cfg files, output folder, boost direction); --cluster, --lattice (and --stream when a cluster
#    has two streams of a lattice, as a09 on Frontier) choose one. No setup import: the cfgs are the cfg<N> folders of the run, so it runs while a gauge
#    file is being copied or after the gauge files are deleted.
#  - on the command line: --q (the entries of pack_list), --particles (particle_list), --keep_dirac (project_proton = False), --ncfg
#  - --ncfg N packs the first N finished cfgs (in cfg order). If N is larger than the number of finished cfgs, it says so and packs all finished cfgs.
#  - finished is checked more closely (below). The z-run leftovers (_paired folders, direction z) are gone: every run stored is a direction run.
#  - a file name longer than 255 characters (Linux limit) gets <n>smears instead of the smearing names of the tag (the a06 tuning tag has eight)
#Everything else is the old packer's: what it writes, the file names, datasets and attributes, n_workers = 16, reading each per-cfg file once per cfg.
#
#Packs the merged per-cfg files of a run per frame and momentum transfer q, for the local analysis. For every (frame, q) of --q it writes three files
#per particle of --particles, each with a cfg axis:
#  C3input: the 2pt of the case that holds q (source weight exp(-i 2pi/Ls q.x_src)); the input of the 3pt with the FF of the same q.
#           Its ensemble mean is zero for q != 0, so it is not a 2pt for the ratio.
#  C2pf:    the plain q = 0 2pt at the sink momenta p_f(pz) of this (frame, q): denominators of the ratio and the GEVP at the sink
#  C2pi:    the plain q = 0 2pt at the source momenta p_i(pz) = p_f(pz) - q: denominators of the ratio and the GEVP at the source
#Frame "forward" (q = 0) writes the C3input file only: at q = 0 that file is also the C2pf and the C2pi file.
#Every file holds one q and has no q axis: to get a q axis, stack the C3input files of several (frame, q).
#
#FINISHED CFG: a cfg is packed only if
#  1. all 12 per-cfg files (6 cases x pion, proton) are on disk under their final names (the main writes each as .tmp and renames it when complete,
#     and skips a cfg that has all 12; a running or stopped cfg has parts/ and fewer files)
#  2. the 12 files open, belong to this cfg (measurements attribute) and have the layout of the first finished cfg (dataset shapes, smear_list, q_list,
#     momentum_list, pz_list), with a t_src_list as long as the t_src axis and the same t_src in all 12
#  3. the numbers it packs are finite and no t_src is all zero (checked while reading)
#Every cfg not packed is printed with the reason. A leftover parts/ next to 12 complete files (job stopped between the merge and the cleanup) is a note only.
#
#Run: Delta    sbatch /projects/biqz/sliu54/GLUON_ANALYSIS_MANUAL/2pt_production/tools/package_2pt_byq_delta.sh --lattice a06 --ncfg 10
#     Frontier sbatch /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/tools/package_2pt_byq_frontier.sh --lattice a09 --stream d
#     (or python3 package_2pt_byq.py --cluster delta --lattice a06 ...). Options:
#  --q forward:0,0,0 sym:2,0,0 ...   the (frame, q) to pack, q in units of 2pi/L; frame sym: P = (p_f + p_i)/2 = (0,0,pz); asy: p_i = (0,0,pz);
#                                    forward: q = 0, p_f = p_i = (0,0,pz). Default: the old pack_list, forward:0,0,0 sym:2,0,0 sym:-2,0,0 sym:0,2,0 sym:0,-2,0
#  --particles pion proton           (default both)
#  --keep_dirac                      keep the proton's open Dirac indices (default: positive-parity projection, described in the projection attribute)
#  --ncfg N                          the first N finished cfgs (default: all finished cfgs)
import os
import re
import sys
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import h5py


#======== the runs: RUNS[cluster][lattice][stream] = folder of the per-cfg files (the gevp_dir of the job), output folder, boost direction ========
#Edit an entry when a run changes (tuning -> production); a lattice with no run on a cluster has {}.
RUNS = {
    "delta": {
        "a09": {"e": dict(pt2_dir="/work/hdd/biqz/sliu54/2pt_production/a09m310_final_production_3072src_streame_direction_x/"
                                  "a09m310_streame_coulomb_rho4p5z2p25-rho1p5_frac0p8-0_smear_direction_x_GEVP_sepq_3072src_phyp_fb_tsep20",
                          save_dir="/work/hdd/biqz/sliu54/2pt_production/packed/a09m310_final_production_byq_streame_direction_x",
                          boost_direction="x")},
        "a06": {"a": dict(pt2_dir="/work/hdd/biqz/sliu54/2pt_production/a06m310_streama_smearing_tuning/2node_gpuA100x4_hostpark/"
                                  "a06m310_streama_smeartune_coulomb_rho1p875-rho2p25-rho2p625-rho5p625z2p8125-rho6p75z3p375-rho7p875z3p9375-rho6p75z3p375f0p7-rho4p5"
                                  "_frac0-0-0-0p8-0p8-0p8-0p7-0_smear_direction_x_GEVP_sepq_32src_phyp_fb_tsep30",
                          save_dir="/work/hdd/biqz/sliu54/2pt_production/packed/a06m310_streama_smearing_tuning_direction_x",
                          boost_direction="x")},          # SMEARING TUNING run (eight smearings, 32 sources per cfg); replace with the production run when it exists
        "a04": {},                                         # no run yet: add the a04 smearing-tuning run when it exists
    },
    "frontier": {
        "a09": {"d": dict(pt2_dir="/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a09m310_final_production_3072src_8gcd_streamd_direction_x/"
                                  "a09m310_streamd_coulomb_rho4p5z2p25-rho1p5_frac0p8-0_smear_direction_x_GEVP_sepq_3072src_phyp_fb_tsep20",
                          save_dir="/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/packed/a09m310_final_production_byq_streamd_direction_x",
                          boost_direction="x"),
                "e": dict(pt2_dir="/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a09m310_final_production_3072src_8gcd_streame_direction_x/"
                                  "a09m310_streame_coulomb_rho4p5z2p25-rho1p5_frac0p8-0_smear_direction_x_GEVP_sepq_3072src_phyp_fb_tsep20",
                          save_dir="/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/packed/a09m310_final_production_byq_streame_direction_x",
                          boost_direction="x")},
        "a06": {},                                         # no run yet
        "a04": {},                                         # no run yet
    },
}
n_workers = 16                     # worker processes reading cfgs in parallel (the main process writes); about 2.5 GB each with the a09 proton, 0.2 GB pion only


parser = argparse.ArgumentParser()
parser.add_argument("--cluster", required=True, choices=["delta", "frontier"])
parser.add_argument("--lattice", required=True, choices=["a04", "a06", "a09"])
parser.add_argument("--stream", default=None, help="needed only when RUNS has two streams of the lattice on the cluster")
parser.add_argument("--q", nargs="+", default=["forward:0,0,0", "sym:2,0,0", "sym:-2,0,0", "sym:0,2,0", "sym:0,-2,0"], help="(frame, q) to pack: frame:qx,qy,qz")
parser.add_argument("--particles", nargs="+", default=["pion", "proton"], choices=["pion", "proton"])
parser.add_argument("--keep_dirac", action="store_true", help="keep the proton's open Dirac indices (default: positive-parity projection)")
parser.add_argument("--ncfg", type=int, default=None, help="pack the first N finished cfgs (default: all finished cfgs)")
args = parser.parse_args()

runs = RUNS[args.cluster][args.lattice]
assert runs, f"RUNS has no {args.lattice} run on {args.cluster}: add it at the top of this file"
if args.stream is None:
    assert len(runs) == 1, f"{args.cluster} has the {args.lattice} streams {list(runs)}: give --stream"
    stream = list(runs)[0]
else:
    assert args.stream in runs, f"--stream {args.stream}: {args.cluster} has the {args.lattice} streams {list(runs)}"
    stream = args.stream
pt2_dir, save_dir, boost_direction = runs[stream]["pt2_dir"], runs[stream]["save_dir"], runs[stream]["boost_direction"]
particle_list = [particle for particle in ["pion", "proton"] if particle in args.particles]
project_proton = not args.keep_dirac
assert args.ncfg is None or args.ncfg >= 1, f"--ncfg {args.ncfg}: give 1 or more"
pack_list = []
for item in args.q:
    frame, q = item.split(":")
    pack_list.append([frame, [int(v) for v in q.split(",")]])

#smear_tag (with _direction_<x, y or z>), number of sources and tsep_max from the folder name: the job script builds it as <tag>_GEVP_sepq_<n_src>src_phyp_fb_tsep<tsep_max>
match = re.fullmatch(r"(.+)_GEVP_sepq_(\d+)src_phyp_fb_tsep(\d+)", os.path.basename(pt2_dir))
assert match, f"{pt2_dir}: the folder name is not <smear_tag>_GEVP_sepq_<n_src>src_phyp_fb_tsep<tsep_max>"
smear_tag, n_src, tsep_max = match.group(1), int(match.group(2)), int(match.group(3))
assert smear_tag.endswith(f"_smear_direction_{boost_direction}"), f"smear_tag {smear_tag}: expected the tag of a direction-{boost_direction} run"
all_cases = ["forward", "sym_0xi", "sym_non0xi", "asy_0xi", "asy_non0xi", "plain"]
frame_cases = {"forward": ["forward"], "sym": ["sym_0xi", "sym_non0xi"], "asy": ["asy_0xi", "asy_non0xi"]}
pt2_names = ["pt2_forward", "pt2_backward"]
os.makedirs(save_dir, exist_ok=True)

def h5_name(case, particle, cfg):
    #a per-cfg file, named as h5_name of the main
    return f"{pt2_dir}/cfg{cfg}/{particle}_{smear_tag}_GEVP_sepq_{case}_phyp_fb_tsep{tsep_max}_cfg{cfg}.h5"


#======== finished, test 1: all 12 files under their final names ========
cfg_folders = sorted(int(name[3:]) for name in os.listdir(pt2_dir) if re.fullmatch(r"cfg\d+", name))
not_packed = {}                                                     # cfg -> why it is not packed
on_disk = []
for cfg in cfg_folders:
    n_final = sum(os.path.exists(h5_name(case, particle, cfg)) for case in all_cases for particle in ["pion", "proton"])
    if n_final < 12:
        parts = os.path.isdir(f"{pt2_dir}/cfg{cfg}/parts")
        not_packed[cfg] = f"not finished: {n_final} of 12 files" + (", parts/ present (running, or stopped before the end of the merge)" if parts else "")
        continue
    on_disk.append(cfg)


#======== finished, test 2: the 12 files open, belong to the cfg and have the layout of the first finished cfg ========
def layout(cfg):
    #(case, particle) -> (dataset shape, smear_list, q_list, momentum_list, pz_list) of the 12 files of one cfg; raises if a file is not right
    lay, t_src = {}, None
    for case in all_cases:
        for particle in ["pion", "proton"]:
            with h5py.File(h5_name(case, particle, cfg), "r") as f:
                attrs = f["pt2_forward"].attrs
                assert [int(v) for v in attrs["measurements"]] == [cfg], f"{particle} {case}: measurements {[int(v) for v in attrs['measurements']]}, not [{cfg}]"
                shape = f["pt2_forward"].shape                                 # (smear, smear, g, g, [dirac, dirac,] t_src, q, pz or p, tsep)
                assert f["pt2_backward"].shape == shape, f"{particle} {case}: pt2_forward {shape}, pt2_backward {f['pt2_backward'].shape}"
                assert len(attrs["t_src_list"]) == shape[-4], f"{particle} {case}: {len(attrs['t_src_list'])} t_src in t_src_list, {shape[-4]} in the data"
                if t_src is None:
                    t_src = [int(v) for v in attrs["t_src_list"]]
                assert [int(v) for v in attrs["t_src_list"]] == t_src, f"{particle} {case}: t_src_list differs from the other files of the cfg"
                lay[case, particle] = (shape, f["smear_list"][:].tolist(), f["q_list"][:].tolist(), f["momentum_list"][:].tolist(), f["pz_list"][:].tolist())
    return lay

ref, finished = None, []
for cfg in on_disk:
    try:
        lay = layout(cfg)
        if ref is None:
            ref, ref_cfg = lay, cfg
        differs = []
        for (case, particle), values in ref.items():
            for name, a, b in zip(["shape", "smear_list", "q_list", "momentum_list", "pz_list"], values, lay[case, particle]):
                if a != b:
                    differs.append(f"{particle} {case} {name}")
        assert not differs, f"layout differs from cfg {ref_cfg}: {differs[:3]}"
        finished.append(cfg)
    except Exception as err:
        not_packed[cfg] = f"damaged or different: {type(err).__name__}: {err}"
print(f"run {pt2_dir}")
print(f"{len(cfg_folders)} cfg folders, {len(finished)} finished: {finished}")
for cfg in sorted(not_packed):
    print(f"  not finished or not right: cfg {cfg}: {not_packed[cfg]}")
assert finished, "no cfg to pack"
for cfg in finished:
    if os.path.isdir(f"{pt2_dir}/cfg{cfg}/parts"):
        print(f"note: cfg {cfg} has all 12 files and a leftover parts/ folder (job stopped between the merge and the cleanup); it is packed")
if args.ncfg is None:
    n_want = len(finished)
elif args.ncfg > len(finished):
    print(f"--ncfg {args.ncfg} is larger than the number of finished cfgs, {len(finished)}: packing all {len(finished)} finished cfgs")
    n_want = len(finished)
else:
    n_want = args.ncfg
    print(f"--ncfg {args.ncfg}: packing the first {n_want} finished cfgs")


#======== read plan, one entry per output file (per particle): the case to read, its q index, and for the plain case the momentum indices of p_f(pz) or p_i(pz) ========
q_in_case = {case: ref[case, "pion"][2] for case in all_cases}
p_plain = ref["plain", "pion"][3]                                     # (99, 3): momenta of the plain 2pt, q = 0
pz_list = ref["forward", "pion"][4]
smear_list = np.array(ref["plain", "pion"][1])                        # rows [rho_T, rho_z, mom_frac]
n_smear = len(smear_list)
assert len({(frame, tuple(q)) for frame, q in pack_list}) == len(pack_list), f"an entry appears twice in --q: {pack_list}"
read_plan = []          # (frame, q, role, case, iq, ip, pf, pi): ip = None keeps the pz axis of the case
for frame, q in pack_list:
    assert frame in frame_cases, f"frame {frame}: use 'sym', 'asy' or 'forward'"
    assert (frame == "forward") == (q == [0, 0, 0]), f"({frame}, {q}): q = [0, 0, 0] is the forward frame, and the forward frame has q = [0, 0, 0] only"
    found = [case for case in frame_cases[frame] if q in q_in_case[case]]
    assert found, f"q = {q} is not in the {frame} frame; it has {[qq for case in frame_cases[frame] for qq in q_in_case[case]]}"
    case = found[0]
    iq = q_in_case[case].index(q)
    pf = np.array(ref[case, "pion"][3])[iq]                           # (pz, 3): p_f of every pz of this q
    pi = pf - np.array(q)                                             # p_i = p_f - q (physical labels of the final 2pt)
    read_plan.append((frame, q, "C3input", case, iq, None, pf, pi))
    if frame != "forward":
        for role, momenta in [("C2pf", pf), ("C2pi", pi)]:
            missing = [p for p in momenta.tolist() if p not in p_plain]
            assert not missing, f"({frame}, {q}) {role}: momenta {missing} are not in the plain case"
            read_plan.append((frame, q, role, "plain", 0, [p_plain.index(p) for p in momenta.tolist()], pf, pi))
cases_used = list(dict.fromkeys(case for _, _, _, case, _, _, _, _ in read_plan))

#notes and parity matrices from the first finished cfg
with h5py.File(h5_name("forward", "pion", ref_cfg), "r") as f:
    pion_attrs = dict(f["pt2_forward"].attrs)
with h5py.File(h5_name("forward", "proton", ref_cfg), "r") as f:
    parity_p = f["parity_p"][:]                                       # (1 + gamma4) / 2
    parity_m = f["parity_m"][:]                                       # (1 - gamma4) / 2
    proton_attrs = dict(f["pt2_forward"].attrs)
smear_names = list(pion_attrs["smear_names"])
file_direction = pion_attrs["boost_direction"] if "boost_direction" in pion_attrs else "z"
assert file_direction == boost_direction, f"RUNS says boost direction {boost_direction}, but the files say {file_direction}"
boost_direction_note = pion_attrs["boost_direction_note"] if "boost_direction_note" in pion_attrs else "boost along lattice z: all labels are lattice labels"
print(f"packing (frame, q) = {pack_list}, particles {particle_list}, proton {'projected' if project_proton else 'with open Dirac indices'}")

def file_name(frame, q, role, particle, n_cfg, tag):
    name_tag = f"{tag}_GEVP_{frame}_q{q[0]}_{q[1]}_{q[2]}_{role}_fb_tsep{tsep_max}_{n_src}src_ncfg{n_cfg}"
    return f"2pt_{name_tag}_{particle}{'_projected' if particle == 'proton' and project_proton else ''}.h5"

def name_tag(n_cfg):
    #smear_tag, or with <n>smears instead of the smearing names when a file name would be longer than 255 characters (Linux limit)
    names = [file_name(frame, q, role, particle, n_cfg, smear_tag) for frame, q, role, _, _, _, _, _ in read_plan for particle in particle_list]
    if max(len(name) for name in names) <= 255:
        return smear_tag
    short = re.sub(r"_coulomb_.*_smear", f"_coulomb_{n_smear}smears_smear", smear_tag)
    names = [file_name(frame, q, role, particle, n_cfg, short) for frame, q, role, _, _, _, _, _ in read_plan for particle in particle_list]
    assert max(len(name) for name in names) <= 255, f"file names too long even with the tag {short}"
    return short


#======== read the cfgs in parallel; the first n_want that pass the number checks are written, in cfg order ========
def read_cfg(cfg):
    #run in a worker process: reads one cfg and returns its source positions and the arrays to write at its row, or the reason it cannot be packed
    try:
        src, rows = {}, {}
        for particle in particle_list:
            whole = {}                                                # case -> {pt2: whole dataset}: each file of this cfg is read once, not once per entry of read_plan
            for i, (frame, q, role, case, iq, ip, pf, pi) in enumerate(read_plan):
                if case not in whole:
                    with h5py.File(h5_name(case, particle, cfg), "r") as f:
                        if not src:
                            for name in ["t_src_list", "x_src_list", "y_src_list", "z_src_list"]:
                                src[name] = np.array(f["pt2_forward"].attrs[name])
                        whole[case] = {pt2: f[pt2][()] for pt2 in pt2_names}     # (smear_snk, smear_src, g_snk, g_src, [dirac,] t_src, q, pz or p, tsep), in one piece
                corr = {}
                for pt2 in pt2_names:
                    corr[pt2] = whole[case][pt2][..., iq, :, :] if ip is None else whole[case][pt2][..., iq, ip, :]     # q index iq; plain case: momenta ip, in the order of pz
                    assert np.all(np.isfinite(corr[pt2])), f"{particle} {case} {pt2}: numbers that are not finite"
                    zero_t = [it for it in range(corr[pt2].shape[-3]) if not np.any(corr[pt2][..., it, :, :])]
                    assert not zero_t, f"{particle} {case} {pt2}: t_src index {zero_t} all zero"
                if particle == "proton" and project_proton:
                    corr["pt2_forward"] = np.einsum("kl,abcdlktpT->abcdtpT", parity_p, corr["pt2_forward"])          # sum_kl parity_p[k,l] M[l,k]
                    corr["pt2_backward"] = -np.einsum("kl,abcdlktpT->abcdtpT", parity_m, corr["pt2_backward"])       # -sum_kl parity_m[k,l] M[l,k]
                for pt2 in pt2_names:
                    rows[(i, particle), pt2] = corr[pt2]
        return cfg, src, rows, None
    except Exception as err:
        return cfg, None, None, f"{type(err).__name__}: {err}"

#the workers are forked copies of this process, started by map before the output files are opened (so they hold none of them);
#map hands the cfgs to the workers as they become free and returns the results in the order of finished
pool = ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context("fork"))
results = pool.map(read_cfg, finished)

tmp_names = {(i, particle): f"{save_dir}/.package_2pt_byq_{os.getpid()}_{i}_{particle}.h5.tmp" for i in range(len(read_plan)) for particle in particle_list}
out = {key: h5py.File(tmp_names[key], "w") for key in tmp_names}       # renamed when complete
dsets = {}
cfg_pack, src_rows = [], []
try:
    for cfg, src, rows, problem in results:
        if problem is not None:
            not_packed[cfg] = f"bad numbers: {problem}"
            print(f"cfg {cfg} left out: {problem}", flush=True)
            continue
        for key, row in rows.items():
            if key not in dsets:                                      # made at the first packed cfg, one row more per cfg
                dsets[key] = out[key[0]].create_dataset(key[1], shape=(0,) + row.shape, maxshape=(None,) + row.shape, chunks=(1,) + row.shape, dtype="<c16")
            dsets[key].resize(len(cfg_pack) + 1, axis=0)
            dsets[key][len(cfg_pack)] = row
        cfg_pack.append(cfg)
        src_rows.append(src)
        print("packed cfg", cfg, flush=True)
        if len(cfg_pack) == n_want:
            break
finally:
    pool.shutdown(cancel_futures=True)                                # the cfgs no worker has started are dropped instead of read
assert cfg_pack, f"no cfg packed: {not_packed}"
if len(cfg_pack) < n_want:
    print(f"only {len(cfg_pack)} cfgs pass the number checks, not {n_want}")
n_cfg = len(cfg_pack)
tag = name_tag(n_cfg)
print(f"packed {n_cfg} cfgs: {cfg_pack}")


#======== datasets and notes, then the final names ========
dirac = [] if project_proton else ["dirac_sink", "dirac_source"]
common_attrs = {
    "gamma_list": pion_attrs["gamma_list"],
    "smearing": pion_attrs["smearing"] + f". Packed smearing axes: smear_sink, smear_source = 0 .. {n_smear - 1}, rows of the smear_list dataset [rho_T, rho_z, mom_frac]",
    "gauge_fixing": pion_attrs["gauge_fixing"],
    "momentum_convention": pion_attrs["momentum_convention"],
    "momentum_transfer": pion_attrs["momentum_transfer"],
    "spatial_sources": pion_attrs["spatial_sources"],
    "time_index": pion_attrs["time_index"],
    "smear_list": smear_list,                                         # rows [rho_T, rho_z, mom_frac] of smear_sink and smear_source
    "source_files": pt2_dir,
    "boost_direction": boost_direction,
    "boost_direction_note": boost_direction_note,
}
role_notes = {
    "C3input": ("2pt of case {case} at q = {q}, weighted at the source with exp(-i 2pi/Ls q.x_src): the 3pt input, to be contracted with the FF of the same q. "
                "Sink momentum p_f = pf_list[iz] = momentum_list[iz]; in the 3pt the source momentum is p_i = pi_list[iz] = p_f - q. "
                "Its ensemble mean is zero for q != 0: the 2pts of the ratio are in the C2pf and C2pi files of this (frame, q)."),
    "C2pf": "plain q = 0 2pt (case plain) at the sink momenta p_f = pf_list[iz] = momentum_list[iz] of ({frame}, q = {q}): ratio denominators and GEVP at the sink",
    "C2pi": "plain q = 0 2pt (case plain) at the source momenta p_i = pi_list[iz] = momentum_list[iz] of ({frame}, q = {q}): ratio denominators and GEVP at the source",
}
frame_note = {"forward": "forward: q = 0, p_f = p_i = (0,0,pz); this file is also the C2pf and the C2pi file",
              "sym": "symmetric: P = (p_f + p_i)/2 = (0,0,pz), p_f = P + q/2, p_i = P - q/2",
              "asy": "asymmetric: p_i = (0,0,pz), p_f = p_i + q"}
for i, (frame, q, role, case, iq, ip, pf, pi) in enumerate(read_plan):
    for particle in particle_list:
        f = out[i, particle]
        f.create_dataset("cfg_list", data=np.array(cfg_pack))
        f.create_dataset("source_layout", data=np.array(["smear" for cfg in cfg_pack], dtype=h5py.string_dtype()))     # as the old packer: every cfg has one smear axis per end
        for name in ["t_src_list", "x_src_list", "y_src_list", "z_src_list"]:
            f.create_dataset(name, data=np.array([src[name] for src in src_rows]))
        f.create_dataset("q", data=np.array(q))
        f.create_dataset("pf_list", data=pf)                          # (pz, 3): p_f of this (frame, q)
        f.create_dataset("pi_list", data=pi)                          # (pz, 3): p_i = p_f - q
        f.create_dataset("momentum_list", data=pf if role in ["C3input", "C2pf"] else pi)     # (pz, 3): sink momentum of the 2pt in this file
        f.create_dataset("pz_list", data=np.array(pz_list))
        f.create_dataset("smear_list", data=smear_list)                   # rows [rho_T, rho_z, mom_frac], checked against every per-cfg file
        f.create_dataset("smear_names", data=np.array(smear_names, dtype=h5py.string_dtype()))
        for key in common_attrs:
            f.attrs[key] = common_attrs[key]
        f.attrs["frame"] = frame
        f.attrs["role"] = role
        f.attrs["kinematic_case"] = case
        f.attrs["kinematics"] = frame_note[frame] + ", pz = pz_list[iz]. " + role_notes[role].format(case=case, q=q, frame=frame)
        f.attrs["packed_by"] = "package_2pt_byq.py " + " ".join(sys.argv[1:])
        if particle == "pion":
            f.attrs["dim_pt2"] = "cfg, smear_sink, smear_source, gamma_sink, gamma_source, t_src, pz, tsep"
            f.attrs["time_reflection"] = pion_attrs["time_reflection"]
            f.attrs["propagator"] = pion_attrs["propagator"]
        else:
            f.create_dataset("parity_p", data=parity_p)
            f.create_dataset("parity_m", data=parity_m)
            f.attrs["dim_pt2"] = ", ".join(["cfg", "smear_sink", "smear_source", "gamma_sink", "gamma_source"] + dirac + ["t_src", "pz", "tsep"])
            f.attrs["diquark"] = proton_attrs["diquark"]
            f.attrs["propagator"] = proton_attrs["propagator"]
            f.attrs["projection"] = ("positive parity: forward sum_kl parity_p[k,l] M[l,k], backward -sum_kl parity_m[k,l] M[l,k] (l = dirac_sink, k = dirac_source); "
                                     "backward tsep = 0 is the source slice projected with parity_m, do not use it") if project_proton else proton_attrs["how_to_project"]
        f.close()
        final = f"{save_dir}/{file_name(frame, q, role, particle, n_cfg, tag)}"
        os.replace(tmp_names[i, particle], final)
        print("saved", final)
if not_packed:
    print(f"not packed ({len(not_packed)}): " + "; ".join(f"cfg {cfg}: {why}" for cfg, why in sorted(not_packed.items())))
