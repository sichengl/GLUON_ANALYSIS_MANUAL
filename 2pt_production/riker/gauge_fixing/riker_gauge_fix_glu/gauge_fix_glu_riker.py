import os
import re
import struct
import argparse
import subprocess
from time import perf_counter
import numpy as np
from setup_gauge_fix_glu_riker import *      # GLU's values, the ensemble table, folders, cfg_list(ensemble, stream)

#Offline Coulomb gauge fixing with GLU on Riker, for --ensemble a09m310, a06m310 or a04m310. Per cfg:
#  1. read the raw MILC file of <ensemble>/gauge_<stream> as the 2pt does (checksum, projection to SU(3)) and take its plaquette. With
#     project_su3 = True (setup) write the projected links to a NERSC file in the work folder
#  2. GLU fixes the projected links, or with project_su3 = False the links of the raw file (every time slice to accuracy 1e-14) and writes the field in double precision as a NERSC file, under a temporary name in
#     <ensemble>/gauge_<stream>_coulomb
#  3. read that file, check GLU's log, the checksum, theta, the plaquette and SU(3), and only then rename it to <name>_nersc.<cfg>
#So a file under the final name is complete and checked. Every cfg gets one line in record_file(ensemble, stream).
#Run by the job script gauge_fix_glu_riker.sh. On the login node:  python gauge_fix_glu_riker.py --ensemble a09m310 --stream e --list
#shows what is done and what is left.

parser = argparse.ArgumentParser()
parser.add_argument("--ensemble", type=str, required=True, choices=sorted(ensembles))
parser.add_argument("--stream", type=str, required=True)              # one of the streams of the ensemble in the setup
parser.add_argument("--icfg", type=int, default=0)                    # starting position in cfg_list(ensemble, stream)
parser.add_argument("--n", type=int, default=1000000)                 # number of cfgs from there (default: all)
parser.add_argument("--list", type=str, nargs="?", const="", help="only list the cfgs; with a file name, write the cfgs still to do into it")
parser.add_argument("--cfgs", type=str, help="file with the cfgs to do, made by --list")
args = parser.parse_args()
ensemble, stream = args.ensemble, args.stream
if stream not in ensembles[ensemble]["streams"]:
    parser.error(f"--stream {stream}: {ensemble} has the streams {sorted(ensembles[ensemble]['streams'])}")
if args.list is None and args.cfgs is None:
    parser.error("use --list or --cfgs")
GLs, GLt = ensembles[ensemble]["GLs"], ensembles[ensemble]["GLt"]
shape = (GLt, GLs, GLs, GLs, 4, 3, 3)            # links in a MILC or NERSC file: (t, z, y, x, direction x y z t, row, column)
job_id = os.environ.get("SLURM_JOB_ID", "nojob")
rank, n_ranks = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NTASKS", 1))


#======== which cfgs: the complete raw files that have no GLU file yet ========
if args.list is not None:
    cfgs = cfg_list(ensemble, stream)[args.icfg:args.icfg + args.n]
    todo = [cfg for cfg in cfgs if not os.path.exists(fixed_file(ensemble, stream, cfg))]
    for cfg in cfg_list(ensemble, stream):        # never mix files with and without the projection: the whole stream, not only the cfgs of this job
        if os.path.exists(fixed_file(ensemble, stream, cfg)):
            with open(fixed_file(ensemble, stream, cfg), "rb") as f:
                projected_before = b"_projected\n" in f.read(1000)      # the label in the header
            assert projected_before == project_su3, f"{fixed_file(ensemble, stream, cfg)}: made with project_su3 = {projected_before}, the setup has {project_su3}"
    print(f"{ensemble} stream {stream}: {len(cfgs)} complete raw files" + (f", cfg {cfgs[0]} to {cfgs[-1]}" if cfgs else ""))
    print(f"fixed with GLU: {len(cfgs) - len(todo)}, to do: {len(todo)}")
    if args.list:
        with open(args.list, "w") as f:
            f.write("".join(f"{cfg}\n" for cfg in todo))
    raise SystemExit(0)


#======== read the raw MILC file as the 2pt does (PyQUDA's io.readMILCGauge with checksum and reunitarize_sigma) ========
def read_raw(filename):
    #96-byte header: 20103, the lattice size (x, y, z, t), 64 characters of time stamp, 0 (site order), two checksums
    with open(filename, "rb") as f:
        header = f.read(96)
    for endian in ["<", ">"]:
        magic, Lx, Ly, Lz, Lt, stamp, order, sum29, sum31 = struct.unpack(f"{endian}5i64siII", header)
        if magic == 20103:
            break
    assert magic == 20103 and (Lx, Ly, Lz, Lt) == (GLs, GLs, GLs, GLt) and order == 0, f"{filename}: wrong MILC header"
    data = np.fromfile(filename, dtype=f"{endian}c8", offset=96).reshape(shape)

    #checksums: word i (32 bit) is rotated left by i % 29 (i % 31) bits, then all words are combined by XOR
    words = data.reshape(-1).view(f"{endian}u4")
    for period, expected in [(29, sum29), (31, sum31)]:
        n = len(words) // period * period
        group = np.bitwise_xor.reduce(words[:n].reshape(-1, period), axis=0, dtype=np.uint32)      # (period,): the words with the same rotation, combined first
        group[:len(words) - n] ^= words[n:].astype(np.uint32)
        shift = np.arange(period, dtype=np.uint32)
        checksum = int(np.bitwise_xor.reduce((group << shift) | (group >> ((32 - shift) % 32))))
        assert checksum == expected, f"{filename}: wrong MILC checksum"

    #PROJECTION to SU(3): row 1 normalized, row 2 made orthogonal to row 1 and normalized, row 3 = (row 1 x row 2)^*. The operations, their order
    #and the array layout are those of PyQUDA's gaugeReunitarize on GLt/8 time slices, so the links are bit for bit the ones PyQUDA reads
    links = np.empty(shape, "<c16")
    n_t = GLt // 8
    for t in range(0, GLt, n_t):
        u = np.ascontiguousarray(data[t:t + n_t].astype("<c16").transpose(5, 6, 4, 0, 1, 2, 3))      # (row,column,direction,t,z,y,x)
        norm_1 = np.linalg.norm(u[0], axis=0)                                            # (direction,t,z,y,x)
        u[0] /= norm_1
        overlap = np.sum(u[0].conj() * u[1], axis=0)
        u[1] -= overlap * u[0]
        norm_2 = np.linalg.norm(u[1], axis=0)
        u[1] /= norm_2
        row_3 = np.cross(u[0], u[1], axis=0).conj()                                      # (column,direction,t,z,y,x)
        sigma = np.sqrt((1 - norm_1)**2 + abs(overlap)**2 + (1 - norm_2)**2 + np.linalg.norm(row_3 - u[2], axis=0)**2)
        assert sigma.max() <= reunitarize_sigma, f"{filename}: a link at t = {t} to {t + n_t - 1} is {sigma.max():.3e} away from SU(3)"      # also stops on nan
        u[2] = row_3
        links[t:t + n_t] = u.transpose(3, 4, 5, 6, 2, 0, 1)
    return links                                                                         # (t,z,y,x,direction,row,column), double precision


#======== write the projected links for GLU: NERSC, full 3 x 3 links in double precision, which GLU copies as they are ========
def write_projected(filename, links, plaq, cfg):
    trace = np.trace(links, axis1=-2, axis2=-1).real.mean() / 3
    checksum = int(links.reshape(-1).view("<u4").sum(dtype=np.uint64)) % 2**32
    header = "BEGIN_HEADER\nHDR_VERSION = 1.0\nDATATYPE = 4D_SU3_GAUGE_3x3\nSTORAGE_FORMAT = 1.0\n"
    header += f"DIMENSION_1 = {GLs}\nDIMENSION_2 = {GLs}\nDIMENSION_3 = {GLs}\nDIMENSION_4 = {GLt}\n"
    header += f"CHECKSUM = {checksum:x}\nLINK_TRACE = {trace:.15f}\nPLAQUETTE = {plaq:.15f}\n"
    header += f"SEQUENCE_NUMBER = {cfg}\nFLOATING_POINT = IEEE64LITTLE\nEND_HEADER\n"
    with open(filename, "wb") as f:
        f.write(header.encode("ascii"))
        links.tofile(f)


#======== read GLU's file: NERSC, full 3 x 3 links in double precision ========
def read_fixed(filename, cfg):
    header = {}
    with open(filename, "rb") as f:
        assert f.readline() == b"BEGIN_HEADER\n", f"{filename} is not a NERSC file"
        for line in iter(f.readline, b"END_HEADER\n"):
            key, value = line.decode("ascii").split("=", 1)
            header[key.strip()] = value.strip()
        offset = f.tell()
    assert header["DATATYPE"] == "4D_SU3_GAUGE_3x3" and int(header["SEQUENCE_NUMBER"]) == cfg, f"{filename}: wrong NERSC header {header}"
    endian = {"IEEE64BIG": ">", "IEEE64LITTLE": "<"}[header["FLOATING_POINT"]]
    links = np.fromfile(filename, dtype=f"{endian}c16", offset=offset).reshape(shape)
    checksum = int(links.reshape(-1).view(f"{endian}u4").sum(dtype=np.uint64)) % 2**32
    assert checksum == int(header["CHECKSUM"], 16), f"{filename}: wrong NERSC checksum"
    return links.astype("<c16")                                                          # (t,z,y,x,direction,row,column)


#======== checks of a field ========
#theta of every time slice, the definition of the 2pt's coulomb_gauge_theta:
#theta = sum_x Re Tr[Delta Delta^dag] / (3 V), Delta = traceless part of D - D^dag, D(x) = sum_{i=x,y,z} [U_i(x - i) - U_i(x)]
def coulomb_theta(links):
    theta = np.zeros(GLt)
    for t in range(GLt):
        D = 0
        for i in range(3):
            U_i = links[t, ..., i, :, :]                              # (z,y,x,row,column); direction i = x, y, z is axis 2, 1, 0
            D = D + np.roll(U_i, 1, axis=2 - i) - U_i
        Delta = D - D.conj().swapaxes(-1, -2)
        Delta = Delta - (np.trace(Delta, axis1=-2, axis2=-1) / 3)[..., None, None] * np.eye(3)
        theta[t] = (abs(Delta)**2).sum() / (3 * GLs**3)
    return theta                                                      # (t,); the 2pt's theta is the mean

#average plaquette Re Tr / 3 over the 6 planes, 1 for unit links
def plaquette(links):
    total = 0
    for t in range(GLt):
        u, u_next = links[t], links[(t + 1) % GLt]                    # (z,y,x,direction,row,column)
        for mu in range(4):
            for nu in range(mu + 1, 4):
                U_mu, U_nu = u[..., mu, :, :], u[..., nu, :, :]
                U_nu_shifted = np.roll(U_nu, -1, axis=2 - mu)         # U_nu(x + mu); mu < nu, so mu is never the time direction
                U_mu_shifted = u_next[..., mu, :, :] if nu == 3 else np.roll(U_mu, -1, axis=2 - nu)      # U_mu(x + nu)
                total += np.vdot(U_nu @ U_mu_shifted, U_mu @ U_nu_shifted).real      # sum over x of Re Tr[U_mu(x) U_nu(x+mu) U_mu(x+nu)^dag U_nu(x)^dag]
    return total / (3 * 6 * GLs**3 * GLt)


#======== gauge fixing ========
def record(cfg, status, text):
    #one line per cfg
    with open(record_file(ensemble, stream), "a") as f:
        f.write(f"{cfg} {status} job {job_id} {text}\n")
    print(f"{status} CFG #{cfg}: {text}", flush=True)

def fix_cfg(cfg):
    raw = raw_file(ensemble, stream, cfg)
    fixed = fixed_file(ensemble, stream, cfg)
    tmp = f"{fixed}.tmp_{job_id}"
    work = work_dir(ensemble, stream, cfg, job_id)
    os.makedirs(work)

    #READ RAW: checksum, projection to SU(3), the plaquette before the gauge fixing. SWITCH project_su3: the links GLU reads
    s = perf_counter()
    links = read_raw(raw)                                             # (t,z,y,x,direction,row,column)
    plaq_raw = plaquette(links)
    if project_su3:
        glu_input, glu_header, label = f"{work}/projected.nersc", "NERSC", f"{ensemble}_{stream}_{cfg}_projected"
        write_projected(glu_input, links, plaq_raw, cfg)
    else:
        glu_input, glu_header, label = raw, "MILC", f"{ensemble}_{stream}_{cfg}"
    del links
    time_read = perf_counter() - s

    #GLU INPUT CARD: GLU's own Coulomb template with our values
    values = {"MODE": "GAUGE_FIXING", "HEADER": glu_header, "GFTYPE": "COULOMB", "STORAGE": "NERSC_NCxNC", "RANDOM_TRANSFORM": "NO",
              "DIM_0": GLs, "DIM_1": GLs, "DIM_2": GLs, "DIM_3": GLt, "CONFNO": cfg, "SEED": cfg, "CONFIG_INFO": label,
              "ACCURACY": glu_accuracy, "MAX_ITERS": glu_max_iters, "GF_TUNE": glu_gf_tune}
    card = subprocess.run([glu_binary, "--autoin=COULOMB"], check=True, capture_output=True, text=True).stdout
    for name, value in values.items():
        card, n_lines = re.subn(rf"(?m)^[ \t]*{name}[ \t]*=.*$", f"{name} = {value}", card)
        assert n_lines == 1, f"GLU's template has {n_lines} lines {name}"
    with open(f"{work}/coulomb.in", "w") as f:
        f.write(card)

    #GLU
    s = perf_counter()
    with open(f"{work}/glu.log", "w") as f:
        subprocess.run([glu_binary, "-i", "coulomb.in", "-c", glu_input, "-o", tmp], cwd=work, stdout=f, stderr=subprocess.STDOUT,
                       check=True, timeout=ensembles[ensemble]["glu_timeout"])
    time_glu = perf_counter() - s

    #GLU LOG: GLU also ends normally when a time slice did not converge, so every slice is checked
    with open(f"{work}/glu.log", errors="replace") as f:
        log = f.read()
    slices = re.findall(r"Slice :: (\d+) \{Stopped by convergence\}\s*\[GF\] Accuracy :: (\S+) \|\| Iterations :: (\d+)\s*\[GF\] Failures :: (\d+)", log)
    iterations = 0
    restarts = 0
    for t, accuracy, n_iter, n_restart in slices:
        assert float(accuracy) <= 10.0**(-glu_accuracy), f"time slice {t} stopped at accuracy {accuracy}"
        iterations += int(n_iter)
        restarts += int(n_restart)
    assert "Unequal" not in log, f"GLU read other links than those of {glu_input} (checksum, plaquette or link trace)"
    assert "(FACG) routines" in log and f"using {glu_threads} thread(s)" in log, "GLU did not run FACG with the expected threads"
    assert sorted(int(row[0]) for row in slices) == list(range(GLt)), f"only {len(slices)} of {GLt} time slices converged"

    #CHECK the file GLU wrote
    s = perf_counter()
    links = read_fixed(tmp, cfg)                                      # (t,z,y,x,direction,row,column)
    theta = coulomb_theta(links)                                      # (t,)
    plaq = plaquette(links)
    su3 = max(abs(u @ u.conj().swapaxes(-1, -2) - np.eye(3)).max() for u in links)
    time_check = perf_counter() - s
    text = (f"project_su3 {project_su3}, theta {theta.mean():.3e} (worst slice {theta.max():.3e}), plaq raw {plaq_raw:.12f} fixed {plaq:.12f}, |U U^dag - 1| {su3:.1e}, "
            f"iterations {iterations}, restarts {restarts}, read {time_read:.1f} s, GLU {time_glu:.1f} s, check {time_check:.1f} s")
    assert theta.max() <= theta_max and abs(plaq - plaq_raw) <= plaq_diff_max and su3 <= su3_max, f"check failed: {text}"      # also stops on nan

    os.rename(tmp, fixed)
    if project_su3:
        os.remove(glu_input)
    record(cfg, "FIXED", text)

with open(args.cfgs) as f:
    my_cfgs = [int(line) for line in f][rank::n_ranks]               # every rank takes every n_ranks-th cfg
print(f"rank {rank} of {n_ranks}: cfgs {my_cfgs}", flush=True)
os.makedirs(os.path.dirname(fixed_file(ensemble, stream, 0)), exist_ok=True)
os.makedirs(os.path.dirname(record_file(ensemble, stream)), exist_ok=True)
n_failed = 0
for cfg in my_cfgs:
    try:
        fix_cfg(cfg)
    except Exception as error:                                        # one bad cfg does not stop the others; its .tmp file and its log stay
        n_failed += 1
        record(cfg, "FAILED", f"{type(error).__name__}: {error}")
print(f"rank {rank}: {len(my_cfgs) - n_failed} fixed, {n_failed} failed", flush=True)
raise SystemExit(1 if n_failed else 0)
