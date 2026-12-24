#package_2pt_production_pair.py (written 2026-12-18): the packer of the pair-layout 2pt production runs (the *_2pt_production_pair_* folders) of
#Delta, Frontier and Fermilab. In their per-cfg files every (p_f, p_i) pair is its own group pf_<x>_<y>_<z>_pi_<x>_<y>_<z> with pt2_forward and
#pt2_backward; pf_list and pi_list list the pairs. The packed files have the layout and names of package_2pt_production.py, so the analysis reads them
#as before. Renamed copy of tools/package_2pt_production.py (md5 99508075), whose header has the history.
#
#Packs the per-cfg files of a run per series: the pairs of one frame and one momentum transfer q, one pair per pz. For every series of --q it writes
#three files per particle of --particles, each with a cfg axis:
#  C3input: the 2pt of the case that holds the series (source weight exp(-i 2pi/Ls q.x_src)); the input of the 3pt with the FF of the same q.
#           Its ensemble mean is zero for q != 0, so it is not a 2pt for the ratio.
#  C2pf:    the plain q = 0 2pt at the sink momenta p_f(pz) of the series: denominators of the ratio and the GEVP at the sink
#  C2pi:    the plain q = 0 2pt at the source momenta p_i(pz) = p_f(pz) - q: denominators of the ratio and the GEVP at the source
#Frame "forward" (q = 0) writes the C3input file only: at q = 0 that file is also the C2pf and the C2pi file.
#
#SERIES: --q frame:qx,qy,qz, or frame:qx,qy,qz:pfx,pfy for Equal_energy_perp_q. pz runs over pz_list; a pz whose pair the run does not have is left out
#(the 16 sym pairs with q_T^2 = 20 exist at pz = 6 only, so their series has one pz).
#  forward               q = 0, p_f = p_i = (0,0,pz)                                                  case forward
#  sym                   P = (p_f + p_i)/2 = (0,0,pz), p_f = P + q/2, p_i = P - q/2                  cases sym_0xi, sym_non0xi
#  asy                   p_i = (0,0,pz), p_f = p_i + q                                               cases asy_0xi, asy_non0xi
#  asy_swap              p_f = (0,0,pz), p_i = p_f - q: asy with initial and final swapped            cases asy_0xi, asy_non0xi
#  Equal_energy_perp_q   p_f = (pfx,pfy,pz), p_i = p_f - q at the same pz: give pfx,pfy, since one q    case Equal_energy_perp_q
#                        has several pairs (q = (1,1,0): p_f,T = (1,0), (0,1), (2,-1) or (-1,2))
#
#FINISHED CFG: a cfg is packed only if
#  1. all 14 per-cfg files (7 cases x pion, proton) are on disk under their final names (the main writes each as .tmp and renames it when complete,
#     and skips a cfg that has all; a running or stopped cfg has parts/ and fewer files)
#  2. these files open, belong to this cfg (measurements attribute), hold the groups of their pf_list and pi_list, and have the layout of the first
#     finished cfg (pair dataset shape, smear_list, pf_list, pi_list, pz_list), with a t_src_list as long as the t_src axis and the same t_src in all
#  3. the numbers it packs are finite and no t_src is all zero (checked while reading)
#Every cfg not packed is printed with the reason. A leftover parts/ next to the complete files (job stopped between the merge and the cleanup) is a note only.
#
#Run: Delta    sbatch --time=04:00:00 /projects/biqz/sliu54/GLUON_ANALYSIS_MANUAL/2pt_production/tools/final_production_tools/package_2pt_production_pair_delta.sh --version mem_opt --lattice a06 --direction x
#     Frontier data: on RIKER (Riker shell, from the folder that should hold the log, after mkdir -p logs):
#              sbatch --time=04:00:00 /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/tools/final_production_tools/package_2pt_production_pair_riker.sh --version mem_opt --lattice a09 --stream streamd --direction x
#     Fermilab sbatch --time=04:00:00 /project/gluonp0/sicheng/gluon_production/2pt_production/tools/final_production_tools/package_2pt_production_pair_fermilab.sh --version pair --lattice a09 --direction x
#     (or python3 package_2pt_production_pair.py --cluster delta --version mem_opt --lattice a06 --direction x ...). Options:
#  --version pair | mem_opt          the 2pt code that made the data: the pair folders, or the memory-optimized ones (mem_opt in their output names)
#  --lattice a04 | a06 | a09,  --direction x | y | z,  --stream streama | streamb | streamc | streamd | streame | unknownstream (needed only when RUNS has several streams)
#  --q forward:0,0,0 sym:2,0,0 ...   the series to pack, q in units of 2pi/L (see SERIES). Default: forward:0,0,0 sym:2,0,0 sym:-2,0,0 sym:0,2,0 sym:0,-2,0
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


#======== the runs: RUNS[cluster][lattice][stream][direction][version] = folder of the per-cfg files (the gevp_dir of the job), output folder ========
#pt2_dir = <current_dir of the setup>/<smear_tag of the setup>_direction_<d>_GEVP_sepq_<n_src>src_phyp_fb_tsep<tsep_max>, as the main builds it.
#Edit an entry when a setup changes its current_dir or smear_tag (a04: the mass is in the name).
CASES = ["forward", "sym_0xi", "sym_non0xi", "asy_0xi", "asy_non0xi", "Equal_energy_perp_q", "plain"]     # 14 per-cfg files: these cases x pion, proton
D = "/work/hdd/biqz/sliu54/2pt_production"                                                       # Delta output root
F = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production"                  # Frontier output root (Orion)
FM = "/lustre2/gluonp0/sliu1/2pt_production"                                                     # Fermilab output root
A09 = "coulomb_rho4p5z2p25-rho1p5_frac0p8-0_smear"          # a09m310 smearings [4.5, 2.25, 0.8], [1.5, 1.5, 0]
A06 = "coulomb_rho6p75z3p375-rho2p25_frac0p8-0_smear"       # a06m310 smearings [6.75, 3.375, 0.8], [2.25, 2.25, 0]
A04 = "m-0.0358_coulomb_rho9z4p5-rho3_frac0p8-0_smear"      # a04m310 mass and smearings [9, 4.5, 0.8], [3, 3, 0]
SRC = {"a09": (3072, 20, "a09m310", A09), "a06": (1536, 30, "a06m310", A06), "a04": (1536, 42, "a04m310", A04)}     # sources per cfg, tsep_max, ensemble, tag (a06, a04: 24 x 4 x 4 x 4 since 2026-12-24)


def run_entry(root, cluster, lattice, stream, d):
    #the folders of both versions of the 2pt code: entry["pair"] and entry["mem_opt"] (the same names with mem_opt_ in them)
    n_src, tsep, ens, tag = SRC[lattice]
    entry = {}
    for version, v in [("pair", ""), ("mem_opt", "mem_opt_")]:
        entry[version] = dict(pt2_dir=f"{root}/{ens}_final_production_pair_{v}{n_src}src_{stream}_{cluster}_direction_{d}/{ens}_{v}{stream}_{cluster}_{tag}_direction_{d}_GEVP_sepq_{n_src}src_phyp_fb_tsep{tsep}",
                              save_dir=f"{root}/packed/{ens}_final_production_pair_{v}byq_{stream}_{cluster}_direction_{d}")
    return entry


RUNS = {
    "delta": {"a09": {"streamd": {d: run_entry(D, "delta", "a09", "streamd", d) for d in "xyz"},
                      "streame": {d: run_entry(D, "delta", "a09", "streame", d) for d in "xyz"}},
              "a06": {"streama": {d: run_entry(D, "delta", "a06", "streama", d) for d in "xyz"}},
              "a04": {"unknownstream": {d: run_entry(D, "delta", "a04", "unknownstream", d) for d in "xyz"}}},
    "frontier": {"a09": {"streama": {d: run_entry(F, "frontier", "a09", "streama", d) for d in "xyz"},
                         "streamb": {d: run_entry(F, "frontier", "a09", "streamb", d) for d in "xyz"},
                         "streamc": {d: run_entry(F, "frontier", "a09", "streamc", d) for d in "xyz"},
                         "streamd": {d: run_entry(F, "frontier", "a09", "streamd", d) for d in "xyz"},
                         "streame": {d: run_entry(F, "frontier", "a09", "streame", d) for d in "xyz"}},
                 "a06": {"streama": {d: run_entry(F, "frontier", "a06", "streama", d) for d in "xyz"}},
                 "a04": {"unknownstream": {d: run_entry(F, "frontier", "a04", "unknownstream", d) for d in "xyz"}}},
    "fermilab": {"a09": {"streame": {d: run_entry(FM, "fermilab", "a09", "streame", d) for d in "xyz"}}},
}
n_workers = 16                     # worker processes reading cfgs in parallel (the main process writes); about 2.5 GB each with the a09 proton, 0.2 GB pion only


parser = argparse.ArgumentParser()
parser.add_argument("--cluster", required=True, choices=["delta", "frontier", "fermilab"])
parser.add_argument("--version", required=True, choices=["pair", "mem_opt"], help="the 2pt code that made the data: pair, or mem_opt (memory-optimized)")
parser.add_argument("--lattice", required=True, choices=["a04", "a06", "a09"])
parser.add_argument("--stream", default=None, help="needed only when RUNS has several streams of the lattice on the cluster")
parser.add_argument("--direction", required=True, choices=["x", "y", "z"], help="boost direction of the run")
parser.add_argument("--q", nargs="+", default=["forward:0,0,0", "sym:2,0,0", "sym:-2,0,0", "sym:0,2,0", "sym:0,-2,0"], help="series to pack: frame:qx,qy,qz or Equal_energy_perp_q:qx,qy,qz:pfx,pfy")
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
assert args.direction in runs[stream], f"--direction {args.direction}: {args.cluster} {args.lattice} {stream} has the directions {list(runs[stream])}"
run = runs[stream][args.direction][args.version]
pt2_dir, save_dir, boost_direction, all_cases = run["pt2_dir"], run["save_dir"], args.direction, CASES
particle_list = [particle for particle in ["pion", "proton"] if particle in args.particles]
project_proton = not args.keep_dirac
assert args.ncfg is None or args.ncfg >= 1, f"--ncfg {args.ncfg}: give 1 or more"
pack_list = []           # [frame, q, p_f,T or None]
for item in args.q:
    parts = item.split(":")
    assert len(parts) in (2, 3), f"--q {item}: write frame:qx,qy,qz or Equal_energy_perp_q:qx,qy,qz:pfx,pfy"
    pf_T = [int(v) for v in parts[2].split(",")] if len(parts) == 3 else None
    pack_list.append([parts[0], [int(v) for v in parts[1].split(",")], pf_T])

#smear_tag (with _direction_<x, y or z>), number of sources and tsep_max from the folder name: the job script builds it as <tag>_GEVP_sepq_<n_src>src_phyp_fb_tsep<tsep_max>
match = re.fullmatch(r"(.+)_GEVP_sepq_(\d+)src_phyp_fb_tsep(\d+)", os.path.basename(pt2_dir))
assert match, f"{pt2_dir}: the folder name is not <smear_tag>_GEVP_sepq_<n_src>src_phyp_fb_tsep<tsep_max>"
assert os.path.isdir(pt2_dir), f"no {args.version} data of this run: {pt2_dir} does not exist"
smear_tag, n_src, tsep_max = match.group(1), int(match.group(2)), int(match.group(3))
assert smear_tag.endswith(f"_smear_direction_{boost_direction}"), f"smear_tag {smear_tag}: expected the tag of a direction-{boost_direction} run"
#the packed names carry ensemble, version (mem_opt), stream, cluster and direction: the old a09 x runs have no cluster in smear_tag, so it is put in after the stream
head = f"{args.lattice}m310_{stream}_" if args.version == "pair" else f"{args.lattice}m310_mem_opt_{stream}_"
assert smear_tag.startswith(head), f"smear_tag {smear_tag}: expected it to start with {head}"
pack_tag = smear_tag if smear_tag.startswith(f"{head}{args.cluster}_") else smear_tag.replace(head, f"{head}{args.cluster}_", 1)
frame_cases = {"forward": ["forward"], "sym": ["sym_0xi", "sym_non0xi"], "asy": ["asy_0xi", "asy_non0xi"], "asy_swap": ["asy_0xi", "asy_non0xi"],
               "Equal_energy_perp_q": ["Equal_energy_perp_q"]}
pt2_names = ["pt2_forward", "pt2_backward"]
n_files = 2 * len(all_cases)                                        # per-cfg files of a finished cfg: 14
os.makedirs(save_dir, exist_ok=True)

def h5_name(case, particle, cfg):
    #a per-cfg file, named as h5_name of the main
    return f"{pt2_dir}/cfg{cfg}/{particle}_{smear_tag}_GEVP_sepq_pair_{case}_phyp_fb_tsep{tsep_max}_cfg{cfg}.h5"


def group_name(pf, pi):
    #the group of one pair in a per-cfg file, named as in the main
    return f"pf_{pf[0]}_{pf[1]}_{pf[2]}_pi_{pi[0]}_{pi[1]}_{pi[2]}"


#======== finished, test 1: all files of the run's cases under their final names ========
cfg_folders = sorted(int(name[3:]) for name in os.listdir(pt2_dir) if re.fullmatch(r"cfg\d+", name))
not_packed = {}                                                     # cfg -> why it is not packed
on_disk = []
for cfg in cfg_folders:
    n_final = sum(os.path.exists(h5_name(case, particle, cfg)) for case in all_cases for particle in ["pion", "proton"])
    if n_final < n_files:
        parts = os.path.isdir(f"{pt2_dir}/cfg{cfg}/parts")
        not_packed[cfg] = f"not finished: {n_final} of {n_files} files" + (", parts/ present (running, or stopped before the end of the merge)" if parts else "")
        continue
    on_disk.append(cfg)


#======== finished, test 2: the files open, belong to the cfg and have the layout of the first finished cfg ========
def layout(cfg):
    #(case, particle) -> (pair dataset shape, smear_list, pf_list, pi_list, pz_list) of the files of one cfg; raises if a file is not right
    lay, t_src = {}, None
    for case in all_cases:
        for particle in ["pion", "proton"]:
            with h5py.File(h5_name(case, particle, cfg), "r") as f:
                attrs = f.attrs
                assert [int(v) for v in attrs["measurements"]] == [cfg], f"{particle} {case}: measurements {[int(v) for v in attrs['measurements']]}, not [{cfg}]"
                pf_list, pi_list = f["pf_list"][:].tolist(), f["pi_list"][:].tolist()
                names = [group_name(pf, pi) for pf, pi in zip(pf_list, pi_list)]
                groups = [name for name in f if isinstance(f[name], h5py.Group)]
                assert len(groups) == len(names) and set(groups) == set(names), f"{particle} {case}: the groups are not those of pf_list and pi_list"
                shape = f[names[0]]["pt2_forward"].shape                       # (smear, smear, g, g, [dirac, dirac,] t_src, tsep): one pair
                assert f[names[0]]["pt2_backward"].shape == shape, f"{particle} {case}: pt2_forward {shape}, pt2_backward {f[names[0]]['pt2_backward'].shape}"
                assert len(attrs["t_src_list"]) == shape[-2], f"{particle} {case}: {len(attrs['t_src_list'])} t_src in t_src_list, {shape[-2]} in the data"
                if t_src is None:
                    t_src = [int(v) for v in attrs["t_src_list"]]
                assert [int(v) for v in attrs["t_src_list"]] == t_src, f"{particle} {case}: t_src_list differs from the other files of the cfg"
                lay[case, particle] = (shape, f["smear_list"][:].tolist(), pf_list, pi_list, f["pz_list"][:].tolist())
    return lay

ref, finished = None, []
for cfg in on_disk:
    try:
        lay = layout(cfg)
        if ref is None:
            ref, ref_cfg = lay, cfg
        differs = []
        for (case, particle), values in ref.items():
            for name, a, b in zip(["shape", "smear_list", "pf_list", "pi_list", "pz_list"], values, lay[case, particle]):
                if a != b:
                    differs.append(f"{particle} {case} {name}")
        assert not differs, f"layout differs from cfg {ref_cfg}: {differs[:3]}"
        finished.append(cfg)
    except Exception as err:
        not_packed[cfg] = f"damaged or different: {type(err).__name__}: {err}"
print(f"run {args.cluster} {args.version} {args.lattice} {stream} direction {boost_direction}: {pt2_dir}")
print(f"cases {all_cases} ({n_files} files per finished cfg, one group per pair); packed names start 2pt_{pack_tag}; output folder {save_dir}")
print(f"{len(cfg_folders)} cfg folders, {len(finished)} finished: {finished}")
for cfg in sorted(not_packed):
    print(f"  not finished or not right: cfg {cfg}: {not_packed[cfg]}")
assert finished, "no cfg to pack"
for cfg in finished:
    if os.path.isdir(f"{pt2_dir}/cfg{cfg}/parts"):
        print(f"note: cfg {cfg} has all {n_files} files and a leftover parts/ folder (job stopped between the merge and the cleanup); it is packed")
if args.ncfg is None:
    n_want = len(finished)
elif args.ncfg > len(finished):
    print(f"--ncfg {args.ncfg} is larger than the number of finished cfgs, {len(finished)}: packing all {len(finished)} finished cfgs")
    n_want = len(finished)
else:
    n_want = args.ncfg
    print(f"--ncfg {args.ncfg}: packing the first {n_want} finished cfgs")


#======== read plan, one entry per output file (per particle): the case to read and the groups of its pairs, in the order of pz ========
pz_list = ref["forward", "pion"][4]
smear_list = np.array(ref["plain", "pion"][1])                        # rows [rho_T, rho_z, mom_frac]
n_smear = len(smear_list)
pairs_in_case = {case: [(tuple(pf), tuple(pi)) for pf, pi in zip(ref[case, "pion"][2], ref[case, "pion"][3])] for case in all_cases}
plain_momenta = [pf for pf, pi in pairs_in_case["plain"]]             # the plain 2pt, q = 0: the pair (p, p) for every momentum


def series(frame, q, pf_T):
    #the pairs of one series in the order of pz: (case, pz list, p_f list, p_i list)
    found = []
    for case in frame_cases[frame]:
        for pf, pi in pairs_in_case[case]:
            if [pf[0] - pi[0], pf[1] - pi[1], pf[2] - pi[2]] != q:
                continue
            if frame == "forward" and pf[:2] == (0, 0):
                pz = pf[2]
            elif frame == "sym" and pf[0] == -pi[0] and pf[1] == -pi[1] and (pf[2] + pi[2]) % 2 == 0:
                pz = (pf[2] + pi[2]) // 2
            elif frame == "asy" and pi[:2] == (0, 0):
                pz = pi[2]
            elif frame == "asy_swap" and pf[:2] == (0, 0):
                pz = pf[2]
            elif frame == "Equal_energy_perp_q" and list(pf[:2]) == pf_T and pf[2] == pi[2]:
                pz = pf[2]
            else:
                continue
            if pz in pz_list:
                found.append((pz, case, pf, pi))
    found.sort()
    pz_found = [pz for pz, case, pf, pi in found]
    assert len(set(pz_found)) == len(pz_found), f"({frame}, {q}, {pf_T}): two pairs at one pz: {found}"
    cases = {case for pz, case, pf, pi in found}
    assert len(cases) <= 1, f"({frame}, {q}, {pf_T}): pairs in several cases {cases}"
    if not found:
        return None
    return list(cases)[0], pz_found, np.array([pf for pz, case, pf, pi in found]), np.array([pi for pz, case, pf, pi in found])


assert len({(frame, tuple(q), tuple(pf_T or [])) for frame, q, pf_T in pack_list}) == len(pack_list), f"an entry appears twice in --q: {pack_list}"
read_plan = []          # (label, q, role, case, group names in the order of pz, pf, pi, pz list)
for frame, q, pf_T in pack_list:
    assert frame in frame_cases, f"frame {frame}: use {list(frame_cases)}"
    assert (frame == "forward") == (q == [0, 0, 0]), f"({frame}, {q}): q = [0, 0, 0] is the forward frame, and the forward frame has q = [0, 0, 0] only"
    assert (frame == "Equal_energy_perp_q") == (pf_T is not None), f"({frame}, {q}, {pf_T}): give p_f,T (frame:qx,qy,qz:pfx,pfy) for Equal_energy_perp_q, and only there"
    one = series(frame, q, pf_T)
    if one is None:
        have = sorted({(pf[0] - pi[0], pf[1] - pi[1], pf[2] - pi[2]) + ((pf[0], pf[1]) if frame == "Equal_energy_perp_q" else ())
                       for case in frame_cases[frame] for pf, pi in pairs_in_case[case]})
        raise AssertionError(f"({frame}, {q}, {pf_T}) has no pair in this run; the q{' and p_f,T' if frame == 'Equal_energy_perp_q' else ''} of the {frame} cases: {have}")
    case, pz_series, pf, pi = one
    label = frame if pf_T is None else f"{frame}_pf{pf_T[0]}_{pf_T[1]}"
    read_plan.append((label, q, "C3input", case, [group_name(a, b) for a, b in zip(pf.tolist(), pi.tolist())], pf, pi, pz_series))
    if frame != "forward":
        for role, momenta in [("C2pf", pf), ("C2pi", pi)]:
            missing = [p for p in momenta.tolist() if tuple(p) not in plain_momenta]
            assert not missing, f"({frame}, {q}) {role}: momenta {missing} are not in the plain case"
            read_plan.append((label, q, role, "plain", [group_name(p, p) for p in momenta.tolist()], pf, pi, pz_series))

#notes and parity matrices from the first finished cfg
with h5py.File(h5_name("forward", "pion", ref_cfg), "r") as f:
    pion_attrs = dict(f.attrs)
with h5py.File(h5_name("forward", "proton", ref_cfg), "r") as f:
    parity_p = f["parity_p"][:]                                       # (1 + gamma4) / 2
    parity_m = f["parity_m"][:]                                       # (1 - gamma4) / 2
    proton_attrs = dict(f.attrs)
smear_names = list(pion_attrs["smear_names"])
file_direction = pion_attrs["boost_direction"] if "boost_direction" in pion_attrs else "z"
assert file_direction == boost_direction, f"RUNS says boost direction {boost_direction}, but the files say {file_direction}"
boost_direction_note = pion_attrs["boost_direction_note"] if "boost_direction_note" in pion_attrs else "boost along lattice z: all labels are lattice labels"
print(f"packing (frame, q, p_f,T) = {pack_list}, particles {particle_list}, proton {'projected' if project_proton else 'with open Dirac indices'}")

def file_name(frame, q, role, particle, n_cfg, tag):
    name_tag = f"{tag}_GEVP_{frame}_q{q[0]}_{q[1]}_{q[2]}_{role}_fb_tsep{tsep_max}_{n_src}src_ncfg{n_cfg}"
    return f"2pt_{name_tag}_{particle}{'_projected' if particle == 'proton' and project_proton else ''}.h5"

def name_tag(n_cfg):
    #pack_tag, or with <n>smears instead of the smearing names when a file name would be longer than 255 characters (Linux limit)
    names = [file_name(frame, q, role, particle, n_cfg, pack_tag) for frame, q, role, _, _, _, _, _ in read_plan for particle in particle_list]
    if max(len(name) for name in names) <= 255:
        return pack_tag
    short = re.sub(r"_coulomb_.*_smear", f"_coulomb_{n_smear}smears_smear", pack_tag)
    names = [file_name(frame, q, role, particle, n_cfg, short) for frame, q, role, _, _, _, _, _ in read_plan for particle in particle_list]
    assert max(len(name) for name in names) <= 255, f"file names too long even with the tag {short}"
    return short


#======== read the cfgs in parallel; the first n_want that pass the number checks are written, in cfg order ========
def read_cfg(cfg):
    #run in a worker process: reads one cfg and returns its source positions and the arrays to write at its row, or the reason it cannot be packed
    try:
        src, rows = {}, {}
        for particle in particle_list:
            for i, (label, q, role, case, names, pf, pi, pz_series) in enumerate(read_plan):
                with h5py.File(h5_name(case, particle, cfg), "r") as f:
                    if not src:
                        for name in ["t_src_list", "x_src_list", "y_src_list", "z_src_list"]:
                            src[name] = np.array(f.attrs[name])
                    corr = {}
                    for pt2 in pt2_names:
                        corr[pt2] = np.stack([f[name][pt2][()] for name in names], axis=-2)     # (smear_snk, smear_src, g_snk, g_src, [dirac,] t_src, pz, tsep)
                for pt2 in pt2_names:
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

tmp_names = {(i, particle): f"{save_dir}/.package_2pt_pair_{os.getpid()}_{i}_{particle}.h5.tmp" for i in range(len(read_plan)) for particle in particle_list}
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
    "momentum_convention": pion_attrs["momentum_convention"] + ". In this packed file the momentum of the 2pt is momentum_list",
    "momentum_transfer": pion_attrs["momentum_transfer"],
    "spatial_sources": pion_attrs["spatial_sources"],
    "time_index": pion_attrs["time_index"],
    "smear_list": smear_list,                                         # rows [rho_T, rho_z, mom_frac] of smear_sink and smear_source
    "source_files": pt2_dir,
    "source_layout": "pair: one group per (p_f, p_i) pair in the per-cfg files",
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
              "asy": "asymmetric: p_i = (0,0,pz), p_f = p_i + q",
              "asy_swap": "asymmetric, initial and final swapped: p_f = (0,0,pz), p_i = p_f - q",
              "Equal_energy_perp_q": "equal energy, q perpendicular to the boost: p_f = (pfx,pfy,pz) (pfx, pfy in the frame name), p_i = p_f - q at the same pz, E_f = E_i, xi = 0, t = -q_T^2"}
for i, (label, q, role, case, names, pf, pi, pz_series) in enumerate(read_plan):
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
        f.create_dataset("pz_list", data=np.array(pz_series))         # the pz of this series (all of pz_list, or the pz its pairs have)
        f.create_dataset("smear_list", data=smear_list)                   # rows [rho_T, rho_z, mom_frac], checked against every per-cfg file
        f.create_dataset("smear_names", data=np.array(smear_names, dtype=h5py.string_dtype()))
        for key in common_attrs:
            f.attrs[key] = common_attrs[key]
        f.attrs["frame"] = label
        f.attrs["role"] = role
        f.attrs["kinematic_case"] = case
        f.attrs["kinematics"] = frame_note[label.split("_pf")[0]] + ", pz = pz_list[iz]. " + role_notes[role].format(case=case, q=q, frame=label)
        f.attrs["packed_by"] = "package_2pt_production_pair.py " + " ".join(sys.argv[1:])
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
        final = f"{save_dir}/{file_name(label, q, role, particle, n_cfg, tag)}"
        os.replace(tmp_names[i, particle], final)
        print("saved", final)
if not_packed:
    print(f"not packed ({len(not_packed)}): " + "; ".join(f"cfg {cfg}: {why}" for cfg, why in sorted(not_packed.items())))
