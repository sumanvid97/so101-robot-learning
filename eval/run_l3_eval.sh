#!/usr/bin/env bash
# Stage 5 arm test (2026-12-15): the act-l3 policies in RUNS on the photographed level 3 setups
# (outputs/benchmark/l3h_test_NN.png). For each setup, one trial per policy, in an order rotated by
# the setup number (interleaved, so drift over a session hits every policy alike). Each trial is
# recorded in outputs/datasets/eval_l3_<run>, and your score is appended to evals.csv.
#
# Usage: ./eval/run_l3_eval.sh <first_setup> <last_setup>      e.g. ./eval/run_l3_eval.sh 1 10
#   DRY_RUN=1 prints the plan without moving the arm or writing evals.csv.
# Execution (user, 2026-12-16): chunk smoothing on all policies (tinker/chunk.py: Gaussian sigma 2 along each chunk,
# 20-step crossfade, 80 of 100 steps played); runs and rows are eval_l3s_<run>. STOCK=1 gives the original stock
# 100-step execution into eval_l3_<run> (setup 1 was run that way on 2026-12-15, 0/5).
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root

RUNS=(tele10:act-l3-tele10/006000 tele20:act-l3-tele20/009000 tele39:act-l3-tele39/024000
      tele10-hand86:act-l3-tele10-hand86/016000 tele20-hand86:act-l3-tele20-hand86/024000)
n=${#RUNS[@]}
if [ -n "${STOCK:-}" ]; then
    prefix=l3; smooth=""; extra=(); tag=""
else
    prefix=l3s; smooth="sigma=2,fade=20"; extra=(--policy.n_action_steps=80); tag=" CHUNK_SMOOTH sigma=2 fade=20 n_action_steps=80"
fi
echo "Execution: ${smooth:+chunk smoothing ${smooth}, }${STOCK:+stock 100-step chunks, }runs eval_${prefix}_<policy>"
first="${1:?usage: ./eval/run_l3_eval.sh <first_setup> <last_setup>}"
last="${2:?usage: ./eval/run_l3_eval.sh <first_setup> <last_setup>}"

for k in $(seq "$first" "$last"); do
    photo=$(printf "outputs/benchmark/l3h_test_%02d.png" "$k")
    [ -e "$photo" ] || { echo "Missing $photo: photograph the setups first." >&2; exit 1; }
    for j in $(seq 0 $((n - 1))); do
        entry=${RUNS[$(( (j + k) % n ))]}; run=${entry%%:*}; ckpt=${entry#*:}
        name="eval_${prefix}_${run}"
        trial=$(( $(grep -c ",${name}," evals.csv || true) + 1 ))
        echo
        echo "=== Setup $k, policy $((j + 1)) of $n (${run}, trial ${trial})"
        if [ -n "${DRY_RUN:-}" ]; then continue; fi
        echo "Place the block, bowl and obstacles to match the faint photo in the viewer, arm at rest."
        echo "Click the viewer and press any key when done: the trial starts right after."
        .venv-0.7/bin/python eval/capture_setup.py --place "$k"
        resume=false; [ -e "outputs/datasets/${name}" ] && resume=true
        RESUME=$resume CHUNK_SMOOTH="$smooth" ./eval/eval_policy.sh "outputs/train/${ckpt}/pretrained_model" "${prefix}_${run}" 1 \
            ${extra[@]+"${extra[@]}"} \
            || echo "(eval/eval_policy.sh exited with an error: score it, or type 'skip' and rerun this one)"
        echo "Score: grasped placed regrasp collision as y/n, then an optional note."
        echo "  e.g. 'y y n n'  or  'y n n y hit the can, block fell'  or  'skip'"
        read -r g p r c note
        if [ "$g" = skip ]; then echo "Not logged."; continue; fi
        yn() { [ "$1" = y ] && echo 1 || echo 0; }
        note=${note//\"/\'}
        echo "$(date +%F),${name},${ckpt}${tag},${trial},l3h_test_$(printf %02d "$k"),no,$(yn "$p"),\"${note}\",3,${k},$(yn "$g"),$(yn "$p"),$(yn "$r"),$(yn "$c")" >> evals.csv
        echo "Logged: setup $k, ${run}, grasped=$g placed=$p regrasp=$r collision=$c"
    done
done
