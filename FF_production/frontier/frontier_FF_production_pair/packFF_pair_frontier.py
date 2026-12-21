#Packs the gluon operator of the per-cfg files of FF_covshift_pair_frontier.py (any ensemble and stream, the q list of the pair-layout 2pt) per momentum
#transfer q, for the local analysis with the packs of tools/package_2pt_production_pair.py: one file per q of --q with a cfg axis, the
#operator on all Lt time slices (no roll to any source). The packed files have the layout and names of the earlier FF packs.
#    python3 packFF_pair_frontier.py --ensemble a09m310 --stream e --smear hyp --boost_direction z                                (q_list below)
#    python3 packFF_pair_frontier.py --ensemble a09m310 --stream e --smear hyp --boost_direction z --q 0,0,0 -2,0,0 2,-1,-2      (these q)
#    python3 packFF_pair_frontier.py --ensemble a09m310 --stream e --smear hyp --boost_direction z --q all                       (every q of the files)
#The values are stored as they are on disk: volume sum with exp(+i 2pi/Ls q.x) at the start point x of the Wilson line, which runs from x to x - w
#along the boost direction. No centering phase is applied. Pair FF(q) with the 2pt of the same q and the same boost direction.
#All cfgs whose per-cfg file exists are packed; the number is in the file names (ncfg). The comments of the earlier versions are in README.txt.
import argparse
import sys
from pathlib import Path
import h5py
import numpy as np
from setup_FF_pair_frontier import ensembles, cfg_list as stream_cfg_list, run_tag, FF_file, ff_dir      # in this folder

#======== the q to pack: one file per q, [qx, qy, qz] in units of 2pi/L, labels as seen from the boost direction. Edit this list, or give --q ========
q_list = [[0, 0, 0], [2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0]]

parser = argparse.ArgumentParser()
parser.add_argument("--ensemble", type=str, required=True, choices=list(ensembles))           # a09m310, a06m310 or a04m310
parser.add_argument("--stream", type=str, required=True)                                      # a stream of the ensemble in the setup file
parser.add_argument("--smear", type=str, required=True, choices=["hyp", "flow"])              # HYP smearing or Wilson flow
parser.add_argument("--boost_direction", type=str, required=True, choices=["x", "y", "z"])    # lattice axis of the Wilson line
parser.add_argument("--q", nargs="+", default=None, help="q to pack instead of q_list: qx,qy,qz qx,qy,qz ..., or all")
#argparse takes a word that starts with "-", as the q -2,0,0, for an option: a space in front of it makes it a value (int() ignores the space)
args = parser.parse_args([" " + word if word.startswith("-") and "," in word else word for word in sys.argv[1:]])
smear = args.smear
boost_direction = args.boost_direction
ensemble = args.ensemble
stream = args.stream
if stream not in ensembles[ensemble]["streams"]:
    parser.error(f"{ensemble} has the streams {list(ensembles[ensemble]['streams'])}, not {stream}")
tag = run_tag(ensemble, stream)                    # a09m310_streame

SAVE_DIR = Path(f"{ff_dir}/{ensemble}_FF_pair_byq_{tag.replace(ensemble + '_', '')}_direction_{boost_direction}")

#======== what to pack ========
if args.q is None:
    q_pack_list = q_list
elif args.q == ["all"]:
    q_pack_list = None                             # every q of the FF files, read from their qlist below
else:
    q_pack_list = [[int(v) for v in q.split(",")] for q in args.q]
cfg_all = stream_cfg_list(ensemble, stream)        # every cfg of the stream: those with a per-cfg file are packed
n_w = 10                                           # Wilson-line lengths w = 0 .. n_w-1
Lt = ensembles[ensemble]["GLt"]
#SMEAR: the number of smearing levels to pack
if smear == "hyp":
    n_level = 9                                    # HYP steps 0 .. 8
    smearing_note = "HYP 4D, alpha = (0.75, 0.6, 0.3), level n = n steps, 0 = unsmeared"
if smear == "flow":
    n_level = 41                                   # all flow levels 0 .. 40
    smearing_note = "Wilson flow, level n = n x 10 steps of 0.01 (flow time 0.1 n), 0 = unsmeared"


#DIRECTION: the direction is in the names of the per-cfg files
def FF_name(cfg):
    return Path(FF_file(ensemble, stream, smear, boost_direction, cfg))

cfg_list = [cfg for cfg in cfg_all if FF_name(cfg).exists()]
print(f"{len(cfg_list)} of {len(cfg_all)} cfgs have a file {FF_name('<cfg>').name} in {FF_name('<cfg>').parent}")
assert cfg_list, "no FF file to pack"

#where each q is in the FF files: its index in qlist
with h5py.File(FF_name(cfg_list[0]), "r") as f:
    q_file = f["qlist"][:].tolist()
    level_file = [int(v) for v in f["corr"].attrs["number_of_smears"]]
    w_file = [int(v) for v in f["corr"].attrs["wilson_line_list"]]
    file_attrs = dict(f.attrs)
    assert f["corr"].attrs["dim_spec"] == f"cfg, munu, rhosig, {smear}, wilson_list, mom, t", "corr: unexpected layout"
    assert f["corr"].shape[-1] == Lt, f"corr: time axis is not {Lt} long"
assert level_file[:n_level] == list(range(n_level)), f"smearing levels of the FF files {level_file} do not start with 0 .. {n_level - 1}"
assert w_file[:n_w] == list(range(n_w)), f"Wilson lines of the FF files {w_file} do not start with 0 .. {n_w - 1}"
if q_pack_list is None:
    q_pack_list = q_file
assert len({tuple(q) for q in q_pack_list}) == len(q_pack_list), f"a q appears twice in q_pack_list: {q_pack_list}"
read_plan = []                                     # (dataset, q index) of every q
for q in q_pack_list:
    assert q in q_file, f"q = {q} is not in the FF files; their q: {q_file}"
    read_plan.append(("corr", q_file.index(q)))
print(f"packing {len(cfg_list)} cfgs, q = {q_pack_list} from {[name for name, _ in read_plan]}")

#one file per q: FF (cfg, munu, rhosig, smearing level, w, t), written as .tmp and renamed when complete
SAVE_DIR.mkdir(parents=True, exist_ok=True)
n_cfg = len(cfg_list)
filenames = [SAVE_DIR / f"FF_{tag}_{smear}0-{n_level - 1}_w0-{n_w - 1}_direction_{boost_direction}_q{q[0]}_{q[1]}_{q[2]}_ncfg{n_cfg}.h5" for q in q_pack_list]
out = [h5py.File(f"{name}.tmp", "w") for name in filenames]
dsets = [f.create_dataset("FF", shape=(n_cfg, 6, 6, n_level, n_w, Lt), dtype="<c16") for f in out]

for icfg, cfg in enumerate(cfg_list):
    print("reading cfg", cfg, flush=True)
    with h5py.File(FF_name(cfg), "r") as f:
        assert [int(v) for v in f["corr"].attrs["config_list"]] == [cfg], f"cfg {cfg}: the file holds cfg {f['corr'].attrs['config_list']}"
        assert f.attrs["boost_direction"] == boost_direction and f.attrs["smear"] == smear, f"cfg {cfg}: the file is {f.attrs['smear']}, direction {f.attrs['boost_direction']}"
        for (name, iq), dset in zip(read_plan, dsets):
            dset[icfg] = f[name][0, :, :, :n_level, :n_w, iq, :]       # (munu, rhosig, smearing level, w, t)

for q, (name, iq), f, filename in zip(q_pack_list, read_plan, out, filenames):
    f.create_dataset("q", data=np.array(q))
    f.create_dataset("cfg_list", data=np.array(cfg_list))
    f.create_dataset(f"{smear}_list", data=np.arange(n_level))
    f.create_dataset("w_list", data=np.arange(n_w))
    f.attrs["dim_FF"] = f"cfg, munu, rhosig, {smear}, w, t"
    f.attrs["munu_order"] = "XY, YZ, XZ, XT, YT, ZT (the same order for rhosig), as seen from the boost direction: see boost_direction_note"
    f.attrs["time_index"] = f"t = absolute time slice 0 .. {Lt - 1}, as in the per-cfg files (not rolled to any source)"
    f.attrs["smear"] = smear
    f.attrs["smearing"] = smearing_note
    f.attrs["boost_direction"] = boost_direction
    f.attrs["boost_direction_note"] = file_attrs["boost_direction_note"]
    f.attrs["q_phase_sign"] = file_attrs["q_phase_sign"]
    f.attrs["momentum_phase"] = str(file_attrs["momentum_phase"]) + ", x = start point of the Wilson line"
    f.attrs["bilocal_direction"] = file_attrs["bilocal_direction"]
    f.attrs["centering"] = ("not applied: for the operator centered at x - w/2 along the boost direction multiply by exp(-i pi q_z w / Ls), "
                            "q_z = the third component of the q label (= 1 for q_z = 0)")
    f.attrs["pairing"] = ("contract with the 2pt of the same q and the same boost direction from tools/package_2pt_production_pair.py (source weight "
                          "exp(-i 2pi/Ls q.x_src)): the 3pt has P_f = P_i + q")
    f.attrs["source_dataset"] = f"{name}, q index {iq}"
    f.attrs["source_files"] = str(FF_name("{cfg}"))
    f.close()
    Path(f"{filename}.tmp").replace(filename)
    print("saved", filename)
