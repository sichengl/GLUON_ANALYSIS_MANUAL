import os

#Settings of the gluon operator (FF) production on Frontier for every ensemble: read by FF_covshift_pair_frontier.py, packFF_pair_frontier.py and
#the job script. To add a stream or an ensemble, add it to the table below.

#one entry per ensemble. GLs, GLt: lattice. grid_size: MPI grid, one GCD per rank, time split only (the grids of the offline gauge fixing). The
#Wilson line and the momentum sums are in space, so the FF code itself needs no neighbour of another rank. streams: stream -> MILC file name before .<cfg>
ensembles = {
    "a09m310": {"GLs": 32, "GLt": 96, "grid_size": [1, 1, 1, 8],            # 1 node
                "streams": {"a": "l3296f211b630m0074m037m440a", "b": "l3296f211b630m0074m037m440b", "c": "l3296f211b630m0074m037m440c",
                            "d": "l3296f211b630m0074m037m440d", "e": "l3296f211b630m0074m037m440e"}},
    "a06m310": {"GLs": 48, "GLt": 144, "grid_size": [1, 1, 1, 8],           # 1 node
                "streams": {"a": "l48144f211b672m0048m024m286a"}},
    "a04m310": {"GLs": 64, "GLt": 192, "grid_size": [1, 1, 1, 16],          # 2 nodes
                "streams": {"unknownstream": "l64192f211b700m00316m0158m188"}},
}

#folders: raw MILC files in gauge_<stream>, Coulomb-gauge-fixed files (MILC, the same file name) in gauge_<stream>_coulomb, written by
#2pt_production/frontier/gauge_fixing_frontier. The FF code reads the fixed files only
milc_dir = "/lustre/orion/lgt132/world-shared/DATA/MILC"
ff_dir = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/FF_production"

def fixed_file(ensemble, stream, cfg):
    return f"{milc_dir}/{ensemble}/gauge_{stream}_coulomb/{ensembles[ensemble]['streams'][stream]}.{cfg}"

#the cfgs of a stream: every complete raw file in gauge_<stream>, in increasing order. This is the list of the gauge-fixing code, so a position
#icfg means the same cfg in both, also while the fixed files are still being written
def cfg_list(ensemble, stream):
    info = ensembles[ensemble]
    folder = f"{milc_dir}/{ensemble}/gauge_{stream}"
    raw_file_bytes = info["GLs"]**3 * info["GLt"] * 4 * 18 * 4 + 96          # MILC single precision links + 96-byte header
    cfgs = []
    for name in os.listdir(folder):
        head, dot, tail = name.rpartition(".")
        if head == info["streams"][stream] and tail.isdigit() and os.path.getsize(f"{folder}/{name}") == raw_file_bytes:
            cfgs.append(int(tail))
    return sorted(cfgs)

#the ensemble and the stream in folder and file names: a09m310_streame, a04m310_unknownstream
def run_tag(ensemble, stream):
    if stream == "unknownstream":
        return f"{ensemble}_unknownstream"
    return f"{ensemble}_stream{stream}"

#one output file per cfg
file_tags = {"hyp": "hyp0-15_w0-15", "flow": "flow0-40_w0-9"}                #smearing levels and Wilson-line lengths of the FF code

def FF_folder(ensemble, stream, boost_direction):
    return f"{ff_dir}/FF_data/{run_tag(ensemble, stream)}_pair_direction_{boost_direction}"

def FF_file(ensemble, stream, smear, boost_direction, cfg):
    return (f"{FF_folder(ensemble, stream, boost_direction)}/"
            f"FF_{run_tag(ensemble, stream)}_opp_pair_{file_tags[smear]}_direction_{boost_direction}_cfg{cfg}.h5")

#QUDA tuning cache: one per ensemble (another local lattice tunes other kernels)
def quda_resource_path(ensemble):
    n_gcd = ensembles[ensemble]["grid_size"][3]
    return f"{ff_dir}/.cache/quda_FF_{ensemble}_{n_gcd}gcd"
