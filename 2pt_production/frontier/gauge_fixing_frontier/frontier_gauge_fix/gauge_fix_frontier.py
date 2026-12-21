import os
import argparse
from time import perf_counter
from pyquda_utils import core, io
from cupy.cuda.runtime import deviceSynchronize
from coulomb_smearing_boost_direction import coulomb_gauge_theta      # in this folder: byte copy of the 2pt production's (the same theta as the 2pt)
from setup_gauge_fix_frontier import *      # gauge-fixing values, the ensemble table, folders, cfg_list(ensemble, stream)

import sys, traceback
from mpi4py import MPI

#STOP ON ERROR: an uncaught error on any rank prints its traceback and kills all ranks of this run at once, so the job ends as FAILED instead of
#hanging until walltime (as in the 2pt production)
def abort_on_error(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.stderr.flush()
    MPI.COMM_WORLD.Abort(1)
sys.excepthook = abort_on_error

#Offline Coulomb gauge fixing on Frontier, for --ensemble a09m310, a06m310 or a04m310. For every cfg of --stream from position --icfg (--n cfgs):
#read the raw MILC file of <ensemble>/gauge_<stream>, fix it with PyQUDA's gauge.fixingOVR at the 2pt production settings (setup file), and write
#it as a MILC file, the format of the raw files (single precision), with the same file name to <ensemble>/gauge_<stream>_coulomb; the Frontier 2pt
#reads it instead of fixing the gauge in every job.
#A file is written only if theta <= theta_max. It is written under a temporary name, read back as the 2pt reads it (readMILCGauge) and checked
#(links within read_back_max of the field in memory: single precision rounding; theta of the read-back field <= theta_max), and only then
#renamed to its final name, so a file under the final name is complete and checked. A cfg whose fixed file exists is skipped.
#Every cfg gets one line in record_file(ensemble, stream): FIXED, HELD (theta above theta_max, no file), BAD (read back failed) or SKIP.
#Run (the job script gauge_fix_frontier.sh starts it):  python3 -m mpi4py gauge_fix_frontier.py --ensemble a09m310 --stream e --icfg 0 --n 20

parser = argparse.ArgumentParser()
parser.add_argument("--ensemble", type=str, required=True, choices=sorted(ensembles))
parser.add_argument("--stream", type=str, required=True)    # one of the streams of the ensemble in the setup
parser.add_argument("--icfg", type=int, required=True)      # starting position in cfg_list(ensemble, stream)
parser.add_argument("--n", type=int, required=True)         # number of cfgs of this run
args = parser.parse_args()
ensemble, stream = args.ensemble, args.stream
if stream not in ensembles[ensemble]["streams"]:
    parser.error(f"--stream {stream}: {ensemble} has the streams {sorted(ensembles[ensemble]['streams'])}")
GLs, GLt, grid_size = ensembles[ensemble]["GLs"], ensembles[ensemble]["GLt"], ensembles[ensemble]["grid_size"]
job_id = os.environ.get("SLURM_JOB_ID", "nojob")


#======== QUDA initialization ========
core.init(grid_size, resource_path=quda_resource_path(ensemble))
latt_info = core.LatticeInfo([GLs, GLs, GLs, GLt])
comm = latt_info.mpi_comm
logger = core.getLogger()

cfgs = cfg_list(ensemble, stream)[args.icfg:args.icfg + args.n]      # every rank lists the same folder
logger.info(f"ensemble {ensemble}, stream {stream}, icfg {args.icfg}, n {args.n}: cfgs {cfgs}")
if latt_info.mpi_rank == 0:
    os.makedirs(os.path.dirname(fixed_file(ensemble, stream, 0)), exist_ok=True)
    os.makedirs(os.path.dirname(record_file(ensemble, stream)), exist_ok=True)
comm.Barrier()

def record(cfg, status, text):
    #one line per cfg, appended by rank 0
    if latt_info.mpi_rank == 0:
        with open(record_file(ensemble, stream), "a") as f:
            f.write(f"{cfg} {status} job {job_id} {text}\n")
    logger.info(f"{status} CFG #{cfg}: {text}")


for cfg in cfgs:
    raw = raw_file(ensemble, stream, cfg)
    fixed = fixed_file(ensemble, stream, cfg)
    if os.path.exists(fixed):                       # only a checked file is renamed to this name
        record(cfg, "SKIP", f"{fixed} exists")
        continue

    #READ GAUGE (as the 2pt production)
    deviceSynchronize()
    s = perf_counter()
    gauge = io.readMILCGauge(raw, checksum=True, reunitarize_sigma=1e-6)
    plaq_raw = gauge.plaquette()
    deviceSynchronize()
    time_read = perf_counter() - s

    #COULOMB GAUGE FIXING of the unsmeared links (as the 2pt production)
    deviceSynchronize()
    s = perf_counter()
    gauge.fixingOVR(gauge_dir=gauge_fix_dir, Nsteps=gauge_fix_Nsteps, verbose_interval=gauge_fix_verbose_interval,
                    relax_boost=gauge_fix_relax_boost, tolerance=gauge_fix_tolerance,
                    reunit_interval=gauge_fix_reunit_interval, stopWtheta=gauge_fix_stopWtheta)
    theta = coulomb_gauge_theta(latt_info, gauge)   # an allreduce: every rank has the same value
    plaq_fixed = gauge.plaquette()                  # gauge invariant: equal to plaq_raw up to rounding
    deviceSynchronize()
    time_fix = perf_counter() - s
    if theta > theta_max:                           # QUDA stops silently after Nsteps
        record(cfg, "HELD", f"theta {theta:.6e} > {theta_max:.0e} after at most {gauge_fix_Nsteps} steps, plaq {plaq_raw[0]:.12f}, "
                            f"fix {time_fix:.1f} s: no file written")
        continue

    #WRITE under a temporary name
    s = perf_counter()
    tmp = f"{fixed}.tmp_{job_id}"
    io.writeMILCGauge(tmp, gauge)
    comm.Barrier()
    time_write = perf_counter() - s

    #READ BACK the temporary file as the 2pt reads it (MILC checksum, reunitarization): the links differ from the field in memory only by the
    #single precision rounding of the file, and the theta the 2pt will see must pass. Only then is the file renamed to its final name, so the
    #final name always means a checked file (if the reader stops with an error, all ranks abort and only the .tmp file is left)
    s = perf_counter()
    back = io.readMILCGauge(tmp, checksum=True, reunitarize_sigma=1e-6)
    diff = comm.allreduce(float(abs(back.data - gauge.data).max()), MPI.MAX)
    theta_back = coulomb_gauge_theta(latt_info, back)
    time_back = perf_counter() - s
    if diff > read_back_max or theta_back > theta_max:
        if latt_info.mpi_rank == 0:
            os.rename(tmp, f"{fixed}.bad_{job_id}")
        comm.Barrier()
        record(cfg, "BAD", f"read back differs: max |diff| {diff:.3e}, theta {theta:.6e} -> {theta_back:.6e}; file kept as {fixed}.bad_{job_id}")
        continue
    if latt_info.mpi_rank == 0:
        os.rename(tmp, fixed)
    comm.Barrier()
    record(cfg, "FIXED", f"theta {theta:.6e}, read back {theta_back:.6e} max |diff| {diff:.1e}, plaq raw {plaq_raw[0]:.12f} fixed {plaq_fixed[0]:.12f}, read {time_read:.1f} s, "
                         f"fix {time_fix:.1f} s, write {time_write:.1f} s, read back {time_back:.1f} s")
    del gauge, back
