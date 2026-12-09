#!/bin/bash
# Parameter sweep for Project/mixed_annulus.py, Project/colliding_front.py or Project/antibiotic_test.py
# on the local machine.
# Double loop: an outer parameter (S_R for mixed_annulus, ANTIBIOTIC_DIFF for colliding_front, the time
# step dt for antibiotic_test) and the antibiotic concentration, optionally repeated over several random
# seeds. The outer parameter "dt" is passed as --dt, any other name as a model --param. Each run goes through
# Scripts/run_sim_server.py. All runs of one sweep are grouped in <out-root>/data/<model>-sweep-<date>/
# together with a log file per run.
#
# Usage: Scripts/paramSweep.sh MODEL [options]
#   MODEL          mixed_annulus, colliding_front or antibiotic_test
#   -t HOURS       max wall-clock time per run, fx. 0.25 for 15 min (default: unset)
#   -T HOURS       simulated time per run, stops every run at the same model time whatever its dt
#                  (default: unset, antibiotic_test: 1)
#                  Stopping: with only -t or only -T that one governs, with both the first reached
#                  stops the run, with neither run_sim_server.py's default of 5 min wall-clock applies
#   -c N           max cells per run (default: 200000, antibiotic_test: 500). For antibiotic_test this
#                  also sets the grid size, keep it the same in every run you want to compare
#   -k NAME        name of the outer loop parameter (default: S_R / ANTIBIOTIC_DIFF / dt depending on MODEL)
#   -v "LIST"      values of the outer loop parameter (default: see below)
#   -a "LIST"      antibiotic values (default: "10")
#   -s "LIST"      seeds, one run per seed (default: "1")
#   -p NAME=VALUE  extra model parameter, passed on as --param, can be repeated
#                  (e.g. -p ANTIBIOTIC_DEG=0.1, the degradation rate by resistant cells, default 0.05)
#   -e STEPS       pickle every STEPS steps (default: 100)
#   -i HOURS       pickle every HOURS of simulated time instead, steps = HOURS/dt per run, so runs with
#                  different dt save at the same times (default: unset, antibiotic_test: 0.05)
#   -n             dry run: only print the commands
#
# Examples:
#   Scripts/paramSweep.sh mixed_annulus -t 0.5 -v "10 100" -a "5 10"
#   Scripts/paramSweep.sh colliding_front -k W_R -v "15 30 60" -p HEIGHT=300 -p ANTIBIOTIC_DEG=0.1
#   Scripts/paramSweep.sh antibiotic_test -v "0.05 0.01 0.005" -T 2 -i 0.1

# Python from the cellmodeller-thesis environment, override with: PYTHON=/path/to/python Scripts/paramSweep.sh ...
PYTHON=${PYTHON:-$HOME/.local/share/mamba/envs/cellmodeller-thesis/bin/python}
OUT_ROOT=${OUT_ROOT:-$HOME/cellmodeller}

# Defaults
MAX_TIME=
MAX_CELLS=200000
ANTIBIOTICS="10"
SEEDS="1"
PICKLE_STEPS=100
PICKLE_INTERVAL=
SIM_TIME=
EXTRA_PARAMS=()
DRY_RUN=0

usage() {
    sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

MODEL=$1
case "$MODEL" in
    mixed_annulus)   LOOP_PARAM=S_R;   LOOP_VALUES="2 10 100 1000 10000" ;;
    colliding_front) LOOP_PARAM=ANTIBIOTIC_DIFF; LOOP_VALUES="1600 2000 2400" ;;
    antibiotic_test) LOOP_PARAM=dt; LOOP_VALUES="0.05 0.025 0.01 0.005 0.0025"
                     ANTIBIOTICS="5"; MAX_CELLS=500; SIM_TIME=1; PICKLE_INTERVAL=0.05 ;;
    *) usage ;;
esac
shift

while getopts "t:T:c:k:v:a:s:p:e:i:n" opt; do
    case "$opt" in
        t) MAX_TIME=$OPTARG ;;
        T) SIM_TIME=$OPTARG ;;
        c) MAX_CELLS=$OPTARG ;;
        k) LOOP_PARAM=$OPTARG ;;
        v) LOOP_VALUES=$OPTARG ;;
        a) ANTIBIOTICS=$OPTARG ;;
        s) SEEDS=$OPTARG ;;
        p) EXTRA_PARAMS+=(--param "$OPTARG") ;;
        e) PICKLE_STEPS=$OPTARG; PICKLE_INTERVAL= ;;
        i) PICKLE_INTERVAL=$OPTARG ;;
        n) DRY_RUN=1 ;;
        *) usage ;;
    esac
done

# Run from the repository root, so the relative model and script paths work from anywhere
cd "$(dirname "$0")/.." || exit 1

if [ ! -x "$PYTHON" ]; then
    echo "Python not found at $PYTHON - set PYTHON=/path/to/python"
    exit 1
fi
if [ ! -d "$OUT_ROOT/data" ]; then
    echo "Output folder $OUT_ROOT/data does not exist - create it first."
    exit 1
fi

# Prints round(a / b), or nothing (and fails) when a is not a whole multiple of b
whole_multiple() {
    awk -v a="$1" -v b="$2" 'BEGIN { n = a / b; r = int(n + 0.5); if (r < 1 || (n - r) ^ 2 > 1e-12) exit 1; print r }'
}

# The dt of a run: the outer loop value when looping over dt, otherwise run_sim_server.py's default
DEFAULT_DT=0.05
for v in $LOOP_VALUES; do
    dt=$DEFAULT_DT; [ "$LOOP_PARAM" = dt ] && dt=$v
    if [ -n "$PICKLE_INTERVAL" ] && ! whole_multiple "$PICKLE_INTERVAL" "$dt" > /dev/null; then
        echo "Pickle interval $PICKLE_INTERVAL is not a whole number of steps of dt = $dt"; exit 1
    fi
    if [ -n "$SIM_TIME" ] && ! whole_multiple "$SIM_TIME" "$dt" > /dev/null; then
        echo "Simulated time $SIM_TIME is not a whole number of steps of dt = $dt"; exit 1
    fi
done

# One folder per sweep, the runs are created inside it by run_sim_server.py (via --name SWEEP/RUN)
SWEEP=$MODEL-sweep-$(date +%y-%m-%d-%H-%M-%S)
SWEEP_DIR=$OUT_ROOT/data/$SWEEP

n_runs=0
for v in $LOOP_VALUES; do for ab in $ANTIBIOTICS; do for seed in $SEEDS; do
    n_runs=$((n_runs + 1))
done; done; done
echo "Sweep $SWEEP: $n_runs runs ($LOOP_PARAM = $LOOP_VALUES; ANTIBIOTIC = $ANTIBIOTICS; SEED = $SEEDS)"
[ -n "$MAX_TIME" ] && echo "Max wall-clock time per run: $MAX_TIME h"
[ -n "$SIM_TIME" ] && echo "Simulated time per run: $SIM_TIME h"
[ -z "$MAX_TIME$SIM_TIME" ] && echo "No -t or -T given: run_sim_server.py's default wall-clock limit applies"
[ -n "$PICKLE_INTERVAL" ] && echo "Pickle every $PICKLE_INTERVAL h of simulated time"
echo "Output: $SWEEP_DIR"
[ $DRY_RUN -eq 0 ] && mkdir -p "$SWEEP_DIR/logs"

i=0
failed=0
for v in $LOOP_VALUES; do
    for ab in $ANTIBIOTICS; do
        for seed in $SEEDS; do
            i=$((i + 1))
            run=${LOOP_PARAM}_${v}-ANTIBIOTIC_${ab}-SEED_${seed}

            # dt is an option of run_sim_server.py, everything else is a model parameter
            if [ "$LOOP_PARAM" = dt ]; then
                dt=$v; loop_arg=(--dt "$v")
            else
                dt=$DEFAULT_DT; loop_arg=(--param "$LOOP_PARAM=$v")
            fi
            pickle_steps=$PICKLE_STEPS
            [ -n "$PICKLE_INTERVAL" ] && pickle_steps=$(whole_multiple "$PICKLE_INTERVAL" "$dt")
            sim_time_arg=()
            [ -n "$SIM_TIME" ] && sim_time_arg=(--sim-time "$SIM_TIME")
            max_time_arg=()
            [ -n "$MAX_TIME" ] && max_time_arg=(--max-time "$MAX_TIME")

            cmd=("$PYTHON" Scripts/run_sim_server.py "Project/$MODEL.py"
                 --max-cells "$MAX_CELLS" --pickle-steps "$pickle_steps"
                 ${max_time_arg[@]+"${max_time_arg[@]}"} ${sim_time_arg[@]+"${sim_time_arg[@]}"}
                 --out-root "$OUT_ROOT" --name "$SWEEP/$run"
                 "${loop_arg[@]}" --param "ANTIBIOTIC=$ab" --param "SEED=$seed"
                 ${EXTRA_PARAMS[@]+"${EXTRA_PARAMS[@]}"})

            if [ $DRY_RUN -eq 1 ]; then
                echo "${cmd[*]}"
                continue
            fi

            echo "[$i/$n_runs] $(date +%H:%M:%S) $run"
            if "${cmd[@]}" > "$SWEEP_DIR/logs/$run.log" 2>&1; then
                echo "    $(tail -n 1 "$SWEEP_DIR/logs/$run.log")"
            else
                failed=$((failed + 1))
                echo "    FAILED, see logs/$run.log: $(tail -n 1 "$SWEEP_DIR/logs/$run.log")"
            fi
        done
    done
done

[ $DRY_RUN -eq 1 ] && exit 0
echo "Finished $n_runs runs, $failed failed. Output: $SWEEP_DIR"
[ $failed -eq 0 ]
