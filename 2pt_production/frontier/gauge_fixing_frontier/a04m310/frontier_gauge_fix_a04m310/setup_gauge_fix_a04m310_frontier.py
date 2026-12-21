import os

#Settings of the offline Coulomb gauge fixing of a04m310 on Frontier (gauge_fix_a04m310_frontier.py). The gauge-fixing values are those of the
#2pt production setups (2pt_production/frontier/final_production_frontier/8gpu/a04m310/*/setup_*.py), so a fixed file holds what the 2pt job
#made in memory before HYP, rounded to single precision by the MILC format.

#lattice and MPI grid (two nodes, 16 GCDs, time split only: 2 nodes used 46 % fewer node-hours than the 4 nodes of the 2pt production for the same
#25000 steps on cfg 1002; one node is not measured)
GLs = 64
GLt = 192
grid_size = [1, 1, 1, 16]

#gauge fixing: the arguments of gauge.fixingOVR, with PyQUDA's names (the 2pt production values)
gauge_fix_dir = 3                   #3 Coulomb gauge (the boosted smearing needs it), 4 Landau
gauge_fix_Nsteps = 80000            #maximum number of overrelaxation steps
gauge_fix_verbose_interval = 500    #QUDA prints theta every 500 steps
gauge_fix_relax_boost = 1.7
gauge_fix_tolerance = 1e-12         #QUDA stops when theta is below this
gauge_fix_reunit_interval = 10
gauge_fix_stopWtheta = 1            #stop on theta (not on the change of the gauge functional)
theta_max = 2e-6                    #a cfg is written only if theta <= theta_max after the fixing (the 2pt production skips cfgs above it)
read_back_max = 1e-6                #largest allowed |read back - field in memory| of a link entry (the MILC file is single precision)

#folders: raw MILC files in gauge_<stream>, fixed files (MILC, the same file name) in gauge_<stream>_coulomb
milc_dir = "/lustre/orion/lgt132/world-shared/DATA/MILC/a04m310"
ensemble = {"unknownstream": "l64192f211b700m00316m0158m188"}      #stream -> file name before .<cfg>; the stream name is the 2pt production's: the folders are gauge_unknownstream and gauge_unknownstream_coulomb

def raw_file(stream, cfg):
    return f"{milc_dir}/gauge_{stream}/{ensemble[stream]}.{cfg}"

def fixed_file(stream, cfg):
    return f"{milc_dir}/gauge_{stream}_coulomb/{ensemble[stream]}.{cfg}"

#the cfgs of a stream: every complete raw file in gauge_<stream> (MILC single precision links + 96-byte header), in increasing order
raw_file_bytes = GLs**3 * GLt * 4 * 18 * 4 + 96
def cfg_list(stream):
    folder = f"{milc_dir}/gauge_{stream}"
    cfgs = []
    for name in os.listdir(folder):
        head, dot, tail = name.rpartition(".")
        if head == ensemble[stream] and tail.isdigit() and os.path.getsize(f"{folder}/{name}") == raw_file_bytes:
            cfgs.append(int(tail))
    return sorted(cfgs)

#QUDA tuning cache of the gauge fixing, and the record of every cfg (one line per cfg and stream)
quda_resource_path = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_gauge_fix_a04m310_16gcd"
record_dir = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/gauge_fix_records/a04m310"
