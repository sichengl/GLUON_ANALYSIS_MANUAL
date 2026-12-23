#!/bin/bash
# Submits one group of the a09m310 2pt production on Frontier: all batches of one stream group in one boost direction.
#   bash submit_a09_2pt.sh <e|d|abc> <z|x|y> [job id]        with a job id, the first batch starts at least 40 minutes after that job started
#   CHECK_JOB=<job id> bash submit_a09_2pt.sh ...            every job waits until that check has passed (afterok), and the check leaves the tuning cache
# Order (2026-12-22, user): z for e, d, abc, then x for e, d, abc, then y for e, d, abc.
# Every batch is 200 cfgs (the last one 200 to 399), one node per cfg, and two jobs: 12 h, then up to 6 h that finishes the cfgs. The first jobs of the
# batches start at least 40 minutes apart: many runs starting together slow each other down (2026-11-26).
# Nothing is submitted unless every raw cfg of the group has its GLU file with the label _projected and the files of the folder have the right md5.
# Submitted batches are written to submitted_jobs.txt in the production folder; a second call skips them.
GROUP=$1; DIR=$2; AFTER=$3
case $GROUP in e|d|abc) ;; *) echo "first argument: e, d or abc"; exit 1;; esac
case $DIR in x|y|z) ;; *) echo "second argument: x, y or z"; exit 1;; esac
P=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production
G=/lustre/orion/lgt132/world-shared/DATA/MILC/a09m310
FOLDER=$P/frontier/final_production_frontier_mem_optimized/8gpu/a09m310/frontier_2pt_production_pair_mem_optimized_a09m310_stream_${GROUP}_direction_$DIR
SCRIPT=2pt_production_pair_mem_optimized_a09m310_stream${GROUP}_frontier.sh
SETUP=setup_2pt_production_pair_a09m310_stream${GROUP}_frontier.py
stop() { echo "NOT SUBMITTED: $1"; exit 1; }

# the code
cd "$FOLDER" || stop "no folder $FOLDER"
grep -q 'projected to SU(3)' $SETUP || stop "upload the new version of this folder first"
md5sum -c --quiet md5sums.txt || stop "a file of the folder is missing or changed"
md5sum $P/tools/final_production_tools/pt2_comm_tools_pair.py | grep -q ^03b5a15b || stop "pt2_comm_tools_pair.py is missing or changed"

# the own build (2026-12-23): the job script must use it, and its tuning cache must exist, or the jobs would stop as soon as they start
grep -q 'sw/pyquda-own/env.sh' $SCRIPT || stop "upload the new version of this folder first (own build)"
[ -n "$CHECK_JOB" ] || [ -s $P/.cache/quda_final_8gcd_own_build/tunecache.tsv ] || stop "no tuning cache of the own build yet: $P/.cache/quda_final_8gcd_own_build/tunecache.tsv"

# the gauge files: for every stream of the group the GLU files are those of the raw cfgs, complete and projected
NCFG=0
for s in $(echo $GROUP | sed 's/./& /g'); do
    NAME=l3296f211b630m0074m037m440$s
    RAW=$(ls $G/gauge_$s | sed -n "s/^$NAME\.\([0-9]*\)$/\1/p" | sort -n)
    GLU=$(find $G/gauge_${s}_coulomb -name "${NAME}_nersc.*" ! -name '*tmp*' -size +1811939327c | sed 's/.*_nersc\.//' | sort -n)
    [ -n "$RAW" ] && [ "$RAW" = "$GLU" ] || stop "stream $s has $(echo $GLU | wc -w) GLU files for $(echo $RAW | wc -w) raw cfgs"
    for c in $GLU; do
        head -c 1000 $G/gauge_${s}_coulomb/${NAME}_nersc.$c | grep -a -q "^ENSEMBLE_LABEL = a09m310_${s}_${c}_projected$" || stop "stream $s cfg $c is not a projected GLU file"
    done
    echo "stream $s: $(echo $GLU | wc -w) cfgs ready"
    NCFG=$((NCFG + $(echo $GLU | wc -w)))
done

# the batches. OK is added to every dependency: without it a job would also start when the job it waits for is cancelled
OK=${CHECK_JOB:+afterok:$CHECK_JOB}
mkdir -p logs
touch submitted_jobs.txt
START=0
while [ $START -lt $NCFG ]; do
    NODES=200
    [ $((NCFG - START)) -lt 400 ] && NODES=$((NCFG - START))
    if grep -q "^icfg $START " submitted_jobs.txt; then
        echo "already submitted: $(grep "^icfg $START " submitted_jobs.txt)"
        AFTER=$(sed -n "s/^icfg $START .* first job \([0-9]*\) .*/\1/p" submitted_jobs.txt)
        if grep -q "^icfg $START .* second job refused" submitted_jobs.txt; then      # only the second job is missing
            J2=$(BOOST_DIRECTION=$DIR ICFG_START=$START STEP_TIME=5.5h sbatch --parsable --time=06:00:00 -N $NODES --dependency=${OK:+$OK,}afterany:$AFTER $SCRIPT) || stop "sbatch refused the second job of icfg $START again"
            sed -i.bak "s/^\(icfg $START .*\) second job refused/\1 second job $J2/" submitted_jobs.txt
            echo "second job $J2  --time=06:00:00 --dependency=afterany:$AFTER"
        fi
    else
        echo "Frontier | a09m310_32c96 stream $GROUP | $SCRIPT | $DIR, 3072 sources, icfg $START-$((START + NODES - 1)), $NODES nodes | $(date -u +%FT%TZ)"
        DEP=$OK${OK:+${AFTER:+,}}${AFTER:+after:$AFTER+40}
        J1=$(BOOST_DIRECTION=$DIR ICFG_START=$START sbatch --parsable --time=12:00:00 -N $NODES ${DEP:+--dependency=$DEP} $SCRIPT) || stop "sbatch refused the first job of icfg $START"
        echo "first job  $J1  --time=12:00:00${DEP:+ --dependency=$DEP}"
        J2=$(BOOST_DIRECTION=$DIR ICFG_START=$START STEP_TIME=5.5h sbatch --parsable --time=06:00:00 -N $NODES --dependency=${OK:+$OK,}afterany:$J1 $SCRIPT) || J2=refused
        echo "second job $J2  --time=06:00:00 --dependency=${OK:+$OK,}afterany:$J1"
        echo "icfg $START nodes $NODES first job $J1 second job $J2 $(date -u +%FT%TZ)" >> submitted_jobs.txt
        [ $J2 = refused ] && stop "sbatch refused the second job of icfg $START (the first one is submitted)"
        AFTER=$J1
    fi
    START=$((START + NODES))
done
echo "group $GROUP $DIR done: $NCFG cfgs. The next group can start after job $AFTER"
squeue --me --start
