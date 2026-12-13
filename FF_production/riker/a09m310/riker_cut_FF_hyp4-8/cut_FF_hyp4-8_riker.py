#Cuts HYP steps 4-8 out of the 20 a09m310 HYP packs (steps 0-8) on Orion, for the local analysis: FF[:, :, :, 4..8].
#Sources (only read, never changed):
#  z stream e: 3pt_production_simple/FF_byq/FF_hyp0-8_w0-9_q*_ncfg800.h5            (old packer 3pt_production_simple/packFF_byq.py, Oct 22)
#  z stream d: 3pt_production_simple/FF_byq_streamd/FF_hyp0-8_w0-9_q*_ncfg798.h5    (old packer packFF_byq_streamd.py, Nov 7)
#  x stream e: FF_production/a09m310_FF_byq_streame_direction_x/FF_a09m310_streame_hyp0-8_w0-9_direction_x_q*_ncfg800.h5   (Riker job 222825, Nov 27)
#  x stream d: FF_production/a09m310_FF_byq_streamd_direction_x/FF_a09m310_streamd_hyp0-8_w0-9_direction_x_q*_ncfg799.h5   (Riker job 222825, Nov 27)
#Output: FF_production/a09m310_FF_hyp4-8/, the names carry the stream and the direction like the local flow packs:
#  FF_stream{e,d}_hyp4-8_w0-9_boostz_q*_ncfg*.h5  and  FF_a09m310_stream{e,d}_hyp4-8_w0-9_direction_x_q*_ncfg*.h5
#Each file is written as .part, checked bit for bit against its source, then renamed. An output that exists already is skipped (a rerun does the rest).
#Every dataset and attribute is copied; hyp_list becomes [4, 5, 6, 7, 8]; two attributes are added: hyp_levels_kept and reduced_from.
#Run on Riker (numpy + h5py only):  python3 cut_FF_hyp4-8_riker.py          (an optional argument replaces ROOT, for a local test)
import os, sys, time, datetime
import numpy as np
import h5py

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL"
OUT_DIR = os.path.join(ROOT, "FF_production", "a09m310_FF_hyp4-8")
KEEP = [4, 5, 6, 7, 8]                   #HYP steps kept
NCFG_BLOCK = 40                          #cfgs per read: 40 x 6 x 6 x 9 x 10 x 96 x 16 B = 0.2 GB

q_list = ["0_0_0", "2_0_0", "-2_0_0", "0_2_0", "0_-2_0"]
#(source folder, source name, output name, ncfg);  {q} is filled in per q
SETS = [("3pt_production_simple/FF_byq",                     "FF_hyp0-8_w0-9_q{q}_ncfg800.h5",                         "FF_streame_hyp4-8_w0-9_boostz_q{q}_ncfg800.h5",                         800),
        ("3pt_production_simple/FF_byq_streamd",             "FF_hyp0-8_w0-9_q{q}_ncfg798.h5",                         "FF_streamd_hyp4-8_w0-9_boostz_q{q}_ncfg798.h5",                         798),
        ("FF_production/a09m310_FF_byq_streame_direction_x", "FF_a09m310_streame_hyp0-8_w0-9_direction_x_q{q}_ncfg800.h5", "FF_a09m310_streame_hyp4-8_w0-9_direction_x_q{q}_ncfg800.h5", 800),
        ("FF_production/a09m310_FF_byq_streamd_direction_x", "FF_a09m310_streamd_hyp0-8_w0-9_direction_x_q{q}_ncfg799.h5", "FF_a09m310_streamd_hyp4-8_w0-9_direction_x_q{q}_ncfg799.h5", 799)]
jobs = [(os.path.join(ROOT, folder, src.format(q=q)), os.path.join(OUT_DIR, out.format(q=q)), q, ncfg) for folder, src, out, ncfg in SETS for q in q_list]

missing = [src for src, _, _, _ in jobs if not os.path.isfile(src)]
assert not missing, f"source files missing, nothing done: {missing}"
os.makedirs(OUT_DIR, exist_ok=True)
print(f"{len(jobs)} files, keep HYP steps {KEEP}, output {OUT_DIR}", flush=True)

for src, out, q, ncfg in jobs:
    if os.path.exists(out):
        print(f"skipped, exists already: {os.path.basename(out)}", flush=True)
        continue
    part = out + ".part"
    if os.path.exists(part):
        os.remove(part)                  #left over from a stopped run
    t0 = time.time()

    #1. write
    with h5py.File(src, "r") as fo, h5py.File(part, "w") as fw:
        assert set(fo.keys()) == {"FF", "cfg_list", "hyp_list", "q", "w_list"}, f"{src}: datasets {list(fo.keys())}"
        hyp_list = list(fo["hyp_list"][()])
        assert hyp_list == list(range(9)), f"{src}: hyp_list {hyp_list}"
        assert [int(v) for v in fo["q"][()]] == [int(v) for v in q.split("_")], f"{src}: q {fo['q'][()]} is not the q of the name"
        d = fo["FF"]                                                   # (cfg, munu:6, rhosig:6, hyp:9, w:10, t:96)
        n = d.shape[0]
        assert d.shape == (ncfg, 6, 6, 9, 10, 96) and len(fo["cfg_list"]) == ncfg, f"{src}: FF {d.shape}, {len(fo['cfg_list'])} cfgs"
        sel = [hyp_list.index(k) for k in KEEP]
        dw = fw.create_dataset("FF", shape=(n, 6, 6, len(KEEP), 10, 96), dtype=d.dtype)   # (cfg, munu:6, rhosig:6, hyp:5, w:10, t:96)
        for i in range(0, n, NCFG_BLOCK):
            dw[i:i + NCFG_BLOCK] = d[i:i + NCFG_BLOCK][:, :, :, sel]
        for k in ["cfg_list", "q", "w_list"]:
            fw[k] = fo[k][()]
        fw["hyp_list"] = np.array(KEEP, dtype=fo["hyp_list"].dtype)
        for k, v in fo.attrs.items():
            fw.attrs[k] = v
        fw.attrs["hyp_levels_kept"] = f"{KEEP}: HYP steps 0-3 left out on {datetime.date.today()} to save disk"
        fw.attrs["reduced_from"] = src

    #2. check bit for bit
    with h5py.File(src, "r") as fo, h5py.File(part, "r") as fr:
        d, dr = fo["FF"], fr["FF"]
        assert dr.shape == (d.shape[0], 6, 6, len(KEEP), 10, 96) and dr.dtype == d.dtype
        for i in range(0, d.shape[0], NCFG_BLOCK):
            a = np.ascontiguousarray(d[i:i + NCFG_BLOCK][:, :, :, sel])
            b = dr[i:i + NCFG_BLOCK]
            assert a.tobytes() == b.tobytes(), f"{src}: FF differs in cfg block {i}"
        for k in ["cfg_list", "q", "w_list"]:
            assert fo[k][()].tobytes() == fr[k][()].tobytes() and fo[k].dtype == fr[k].dtype, f"{src}: {k} differs"
        assert list(fr["hyp_list"][()]) == KEEP
        for k, v in fo.attrs.items():
            assert np.array_equal(fr.attrs[k], v), f"{src}: attr {k} differs"

    #3. rename
    os.rename(part, out)
    print(f"OK {os.path.basename(out)}  {os.path.getsize(src) / 1e9:.2f} -> {os.path.getsize(out) / 1e9:.2f} GB  {time.time() - t0:.0f} s", flush=True)

n_out = len([f for f in os.listdir(OUT_DIR) if f.endswith(".h5")])
n_part = len([f for f in os.listdir(OUT_DIR) if f.endswith(".part")])
print(f"done: {n_out} .h5 and {n_part} .part in {OUT_DIR}", flush=True)
