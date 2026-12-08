#Reads QUDA's halo-method profile files (<tuning cache>/profile_<method>_<jobid>_0_async.tsv, written when a job ends normally) and prints,
#for every file, the seconds per lattice size. Every multigrid level has its own lattice size, so this is the time per level:
#    24x48x48x18  fine grid (one checkerboard of 48 x 48 x 48 x 18 per GPU)
#    6x12x12x6    middle level with blocks 4 x 4 x 4 x 3  (4x8x8x6 with blocks 6 x 6 x 6 x 3)
#    3x6x6x2      coarsest level                          (2x4x4x2 with blocks 6 x 6 x 6 x 3)
#The seconds are QUDA's estimate: (time of one call when the kernel was tuned) x (number of calls), for the whole job (setup and solves).
#LEVEL TEST (2026-12-05), new file, Python 3 without packages. Run:   python3 read_quda_profile.py <tuning cache>/profile_method_*_0_async.tsv
import sys

for path in sys.argv[1:]:
    seconds, calls = {}, {}                              # per lattice size
    for line in open(path, errors="replace"):
        fields = [field.strip() for field in line.split("\t")]      # total time, percent, cumulative percent, calls, time per call, volume, name, ...
        if len(fields) < 7:
            continue
        try:
            total, n_calls = float(fields[0]), int(fields[3])
        except ValueError:
            continue                                     # the two header lines
        seconds[fields[5]] = seconds.get(fields[5], 0.0) + total
        calls[fields[5]] = calls.get(fields[5], 0) + n_calls
    whole = sum(seconds.values())
    print(f"== {path}: {whole:.1f} s in all")
    for volume in sorted(seconds, key=seconds.get, reverse=True):
        print(f"    {volume:>16s} {seconds[volume]:9.1f} s {100 * seconds[volume] / whole:5.1f} %   {calls[volume]:9d} calls   {1e6 * seconds[volume] / calls[volume]:8.1f} microseconds per call")
