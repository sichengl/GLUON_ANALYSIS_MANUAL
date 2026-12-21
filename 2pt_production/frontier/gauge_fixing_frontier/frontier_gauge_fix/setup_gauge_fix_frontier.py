import os

#Settings of the offline Coulomb gauge fixing on Frontier (gauge_fix_frontier.py), for a09m310, a06m310 and a04m310. The gauge-fixing values are
#those of the 2pt production setups (2pt_production/frontier/final_production_frontier/8gpu/<ensemble>/*/setup_*.py), so a fixed file holds what
#the 2pt job made in memory before HYP, rounded to single precision by the MILC format.

#gauge fixing: the arguments of gauge.fixingOVR, with PyQUDA's names (the 2pt production values, the same for every ensemble)
gauge_fix_dir = 3                   #3 Coulomb gauge (the boosted smearing needs it), 4 Landau
gauge_fix_Nsteps = 80000            #maximum number of overrelaxation steps
gauge_fix_verbose_interval = 500    #QUDA prints theta every 500 steps
gauge_fix_relax_boost = 1.7
gauge_fix_tolerance = 1e-12         #QUDA stops when theta is below this
gauge_fix_reunit_interval = 10
gauge_fix_stopWtheta = 1            #stop on theta (not on the change of the gauge functional)
theta_max = 2e-6                    #a cfg is written only if theta <= theta_max after the fixing (the 2pt production skips cfgs above it)
read_back_max = 1e-6                #largest allowed |read back - field in memory| of a link entry (the MILC file is single precision)

#every ensemble: lattice, MPI grid (time split only) and its streams (stream -> file name before .<cfg>)
ensembles = {
    "a09m310": {"GLs": 32, "GLt": 96, "grid_size": [1, 1, 1, 8],       #one node, 8 GCDs: the grid of the Frontier a09m310 2pt production
                "streams": {"a": "l3296f211b630m0074m037m440a", "b": "l3296f211b630m0074m037m440b", "c": "l3296f211b630m0074m037m440c",
                            "d": "l3296f211b630m0074m037m440d", "e": "l3296f211b630m0074m037m440e"}},
    "a06m310": {"GLs": 48, "GLt": 144, "grid_size": [1, 1, 1, 8],      #one node, 8 GCDs: the grid of the Frontier a06m310 2pt production
                "streams": {"a": "l48144f211b672m0048m024m286a"}},
    "a04m310": {"GLs": 64, "GLt": 192, "grid_size": [1, 1, 1, 16],     #two nodes, 16 GCDs: 46 % fewer node-hours than 4 nodes for 25000 steps on cfg 1002
                "streams": {"unknownstream": "l64192f211b700m00316m0158m188"}},      #the 2pt production's stream name: folders gauge_unknownstream(_coulomb)
}

#folders: raw MILC files in <milc_root>/<ensemble>/gauge_<stream>, fixed files (MILC, the same file name) in .../gauge_<stream>_coulomb
milc_root = "/lustre/orion/lgt132/world-shared/DATA/MILC"
scratch = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL"

def raw_file(ensemble, stream, cfg):
    return f"{milc_root}/{ensemble}/gauge_{stream}/{ensembles[ensemble]['streams'][stream]}.{cfg}"

def fixed_file(ensemble, stream, cfg):
    return f"{milc_root}/{ensemble}/gauge_{stream}_coulomb/{ensembles[ensemble]['streams'][stream]}.{cfg}"

#the cfgs of a stream: every complete raw file in gauge_<stream> (MILC single precision links + 96-byte header), in increasing order
def cfg_list(ensemble, stream):
    e = ensembles[ensemble]
    raw_file_bytes = e["GLs"]**3 * e["GLt"] * 4 * 18 * 4 + 96
    folder = f"{milc_root}/{ensemble}/gauge_{stream}"
    cfgs = []
    for name in os.listdir(folder):
        head, dot, tail = name.rpartition(".")
        if head == e["streams"][stream] and tail.isdigit() and os.path.getsize(f"{folder}/{name}") == raw_file_bytes:
            cfgs.append(int(tail))
    return sorted(cfgs)

#QUDA tuning cache of the gauge fixing (one per ensemble and GCD count), and the record of every cfg (one file per ensemble and stream)
def quda_resource_path(ensemble):
    n_gcd = ensembles[ensemble]["grid_size"][3]
    return f"{scratch}/2pt_production/.cache/quda_gauge_fix_{ensemble}_{n_gcd}gcd"

def record_file(ensemble, stream):
    return f"{scratch}/gauge_fix_records/{ensemble}/gauge_fix_{stream}.txt"
