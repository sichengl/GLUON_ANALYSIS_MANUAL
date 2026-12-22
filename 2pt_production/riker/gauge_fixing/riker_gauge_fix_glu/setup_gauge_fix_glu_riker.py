import os

#Settings of the offline Coulomb gauge fixing with GLU on Riker (gauge_fix_glu_riker.py), for a09m310, a06m310 and a04m310.
#The raw files and the output folders are those of the PyQUDA code (frontier/gauge_fixing_frontier/frontier_gauge_fix). The file name tells the two
#apart: <name>.<cfg> is a MILC file fixed with PyQUDA, <name>_nersc.<cfg> is a NERSC file fixed with GLU (gauge_format in the 2pt setups).

#the GLU program: double precision, FFTW, Fourier accelerated conjugate gradient (FACG), github.com/RJHudspith/GLU commit c159bbf
glu_binary = os.path.expanduser("~/software/GLU/riker/ready/bin/GLU")
glu_threads = 16                    #OpenMP threads of one GLU run (the job runs 8 GLU at the same time on one 128-core node)

#gauge fixing: GLU's own parameters (the values of the Riker batches 240061, 240615 and 241107)
glu_accuracy = 14                   #every time slice stops at GLU's accuracy <= 1e-14
glu_max_iters = 10000               #iterations of one time slice before GLU restarts it from a random gauge transformation
glu_gf_tune = 0.08                  #step length of the FACG

#SWITCH (2026-12-22, user): project the raw links to SU(3) before the gauge fixing?
#True:  yes, with the operations of PyQUDA's reader; GLU reads the projected links. Label in the header of the fixed file: <ensemble>_<stream>_<cfg>_projected
#False: no, GLU reads the raw single precision links itself and makes them SU(3) only after the gauge fixing. Label: <ensemble>_<stream>_<cfg>
#The two give other Gribov copies on some time slices and the file names are the same: the job stops if the output folder has files of the other kind
project_su3 = True

#checks of the fixed field, on the file GLU wrote
theta_max = 1e-12                   #theta of the 2pt (coulomb_gauge_theta); 1e-12 is the target at which PyQUDA's fixingOVR stops
plaq_diff_max = 1e-7                #|plaquette fixed - raw|: the plaquette is gauge invariant
su3_max = 1e-10                     #largest |U U^dag - 1| of a link (PyQUDA does not reunitarize a double precision NERSC file)
reunitarize_sigma = 1e-6            #raw file, checked and projected as in io.readMILCGauge(file, checksum=True, reunitarize_sigma=1e-6)

#every ensemble: lattice, time limit of one GLU run in seconds, streams (stream -> file name before .<cfg>)
ensembles = {
    "a09m310": {"GLs": 32, "GLt": 96, "glu_timeout": 1800,         #GLU measured: about 86 s per cfg on 16 cores
                "streams": {"a": "l3296f211b630m0074m037m440a", "b": "l3296f211b630m0074m037m440b", "c": "l3296f211b630m0074m037m440c",
                            "d": "l3296f211b630m0074m037m440d", "e": "l3296f211b630m0074m037m440e"}},
    "a06m310": {"GLs": 48, "GLt": 144, "glu_timeout": 4 * 3600,    #GLU never run on this lattice: the limit is a guess
                "streams": {"a": "l48144f211b672m0048m024m286a"}},
    "a04m310": {"GLs": 64, "GLt": 192, "glu_timeout": 10 * 3600,   #GLU never run on this lattice: the limit is a guess
                "streams": {"unknownstream": "l64192f211b700m00316m0158m188"}},
}

#folders: raw MILC files in <milc_root>/<ensemble>/gauge_<stream>, GLU's fixed files (NERSC, double precision) in .../gauge_<stream>_coulomb
milc_root = "/lustre/orion/lgt132/world-shared/DATA/MILC"
scratch = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL"

def raw_file(ensemble, stream, cfg):
    return f"{milc_root}/{ensemble}/gauge_{stream}/{ensembles[ensemble]['streams'][stream]}.{cfg}"

def fixed_file(ensemble, stream, cfg):
    return f"{milc_root}/{ensemble}/gauge_{stream}_coulomb/{ensembles[ensemble]['streams'][stream]}_nersc.{cfg}"

#the cfgs of a stream: every complete raw file in gauge_<stream> (MILC single precision links + 96-byte header), in increasing order
def cfg_list(ensemble, stream):
    raw_file_bytes = ensembles[ensemble]["GLs"]**3 * ensembles[ensemble]["GLt"] * 4 * 18 * 4 + 96
    folder = f"{milc_root}/{ensemble}/gauge_{stream}"
    cfgs = []
    for name in os.listdir(folder):
        head, dot, tail = name.rpartition(".")
        if head == ensembles[ensemble]["streams"][stream] and tail.isdigit() and os.path.getsize(f"{folder}/{name}") == raw_file_bytes:
            cfgs.append(int(tail))
    return sorted(cfgs)

#work folder of one cfg (GLU's input card and log; with project_su3 the projected links while GLU runs), and the record of every cfg
def work_dir(ensemble, stream, cfg, job_id):
    return f"{scratch}/gauge_fix_glu_work/{ensemble}/stream{stream}/{job_id}/cfg{cfg}"

def record_file(ensemble, stream):
    return f"{scratch}/gauge_fix_records/{ensemble}/gauge_fix_glu_{stream}.txt"
