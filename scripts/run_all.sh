#!/usr/bin/env bash
# Run every aggregation method for a few rounds and report which ones work.
#
#     bash scripts/run_all.sh                        # 10 rounds each (default)
#     bash scripts/run_all.sh 5                      # shorter
#     bash scripts/run_all.sh 100 fltrust fedcorr    # only these, full length
#
# WHY THIS EXISTS
# Eleven of the twelve defenses have never executed. Booking thirty hours of shared GPU
# for full runs before knowing which of them even start would be a poor trade - a method
# that crashes at round 2 crashes at round 2 whether the run was booked for 10 rounds or
# 100.
#
# Every run is stamped experiment.kind=smoke, so the manifest records it as
# non-scientific and every round logs a warning. Ten rounds of a 100-client federation
# is a model at roughly 30% accuracy: it proves the code path runs end to end, and
# proves nothing about the method.
#
# Failures do not stop the sweep. The point is to learn about ALL of them in one pass.
#
# SPLITTING ACROSS TERMINALS
# The cards are not saturated by one stream (see scripts/gpu_report.sh), so two of these
# running side by side finish sooner than one after the other. Pass disjoint method
# lists, and keep the expensive ones - multikrum, fedcorr - in different streams.

set -u
ROUNDS="${1:-10}"
shift 2>/dev/null || true

ALL_METHODS=(
  fedavg            # reference, already known to work - a canary for the harness
  trimmed_mean multikrum                  # classical (median/krum dropped, D-035)
  fltrust fldetector                      # root set, temporal
  foolsgold contra lfighter               # similarity, clustering
  fedcorr fednoro                         # federated noisy-label
  feddiff                                 # ours - expected to refuse, bands unset
)
if [ "$#" -gt 0 ]; then
  METHODS=("$@")
else
  METHODS=("${ALL_METHODS[@]}")
fi

# --- disk, before anything writes ------------------------------------------------
# Each run keeps the output-layer block for every client every round (P-002): about
# 1.2 MB per round at 100 clients, plus roughly 0.3 MB of per-round signal JSON. Call
# it 1.5 MB per round per method and check up front, because running out of disk at
# hour five loses the whole sweep and leaves a half-written run directory behind.
FREE_MB=$(df -Pm . | awk 'NR==2 {print $4}')

STAMP=$(date +%Y%m%d-%H%M%S)
LOGDIR="logs/sweep_${STAMP}"
mkdir -p "$LOGDIR"

NEED_MB=$(( ${#METHODS[@]} * ROUNDS * 15 / 10 ))
if [ "$FREE_MB" -lt "$NEED_MB" ]; then
  echo "NOT ENOUGH DISK: ${FREE_MB} MiB free, this sweep needs about ${NEED_MB} MiB."
  echo "  ${#METHODS[@]} methods x ${ROUNDS} rounds x ~1.5 MiB of dumps and signals."
  echo "  Free space, or drop dump.output_layer, before starting."
  exit 1
fi

echo "==================================================================="
echo " SWEEP: ${#METHODS[@]} method(s) x ${ROUNDS} rounds, sequential"
echo " disk: ${FREE_MB} MiB free, this needs about ${NEED_MB} MiB"
echo " logs -> ${LOGDIR}/     (tail -f any of them to watch a method)"
echo " every run is stamped kind=smoke; these numbers are NOT results"
echo "==================================================================="

declare -a NAMES STATUS DETAIL
START_ALL=$(date +%s)

for method in "${METHODS[@]}"; do
  # The reference config is cifar10n_fedavg_baseline.yaml, not ..._fedavg.yaml, and it is
  # referenced by name from the docs and from the control config. Map that one name here
  # rather than renaming a file other things point at.
  CONFIG="configs/cifar10n_${method}.yaml"
  [ "$method" = "fedavg" ] && CONFIG="configs/cifar10n_fedavg_baseline.yaml"
  if [ ! -f "$CONFIG" ]; then
    NAMES+=("$method"); STATUS+=("NO CONFIG"); DETAIL+=("$CONFIG missing")
    printf "  %-14s SKIP  no config\n" "$method"
    continue
  fi

  LOG="${LOGDIR}/${method}.log"
  START=$(date +%s)

  # Backgrounded and polled rather than run in the foreground. A method takes tens of
  # minutes; the first version of this script printed "running ..." with no newline, so
  # the line sat motionless the whole time and was indistinguishable from a hang.
  python -m feddiff --config "$CONFIG" \
      --set experiment.kind=smoke \
      --set "federation.num_rounds=${ROUNDS}" \
      --tag "sweep_${method}" \
      > "$LOG" 2>&1 &
  RUN_PID=$!

  while kill -0 "$RUN_PID" 2>/dev/null; do
    DONE=$(grep -cE '\| round +[0-9]+' "$LOG" 2>/dev/null || true)
    printf "\r  %-14s round %3s/%-4s %5ss elapsed        " \
           "$method" "${DONE:-0}" "$ROUNDS" "$(( $(date +%s) - START ))"
    sleep 10
  done
  wait "$RUN_PID"
  CODE=$?
  ELAPSED=$(( $(date +%s) - START ))
  printf "\r  %-14s" "$method"

  NAMES+=("$method")
  case $CODE in
    0)
      STATUS+=("OK")
      DETAIL+=("${ELAPSED}s  ~$(awk "BEGIN{printf \"%.2f\", ${ELAPSED}/${ROUNDS}/60}") min/round")
      printf " OK          %6ss  ~%s min/round\n" \
             "$ELAPSED" "$(awk "BEGIN{printf \"%.2f\", ${ELAPSED}/${ROUNDS}/60}")" ;;
    3)
      # The decision gate, not a failure: the config refuses to run until a threshold has
      # been chosen, which is what stops an uncalibrated number reaching a result.
      STATUS+=("NEEDS DECISION")
      DETAIL+=("$(grep -m3 -E '^  - ' "$LOG" | tr -d '\n' | sed 's/  */ /g')")
      printf " GATE        unmade decision\n" ;;
    2)   STATUS+=("NO CONFIG");   DETAIL+=("config not found"); printf " SKIP\n" ;;
    130) STATUS+=("INTERRUPTED"); DETAIL+=("ctrl-c");           printf " INTERRUPTED\n"; break ;;
    *)
      STATUS+=("FAILED")
      DETAIL+=("$(grep -m1 -E '^[A-Za-z_.]+(Error|Exception):' "$LOG" \
                 || echo "exit ${CODE}")")
      printf " FAILED      exit %s, see %s\n" "$CODE" "$LOG" ;;
  esac
done

TOTAL=$(( $(date +%s) - START_ALL ))

echo
echo "==================================================================="
echo " SUMMARY   (total $(( TOTAL / 60 )) min)"
echo "==================================================================="
OK=0; BAD=0
for i in "${!NAMES[@]}"; do
  printf "  %-14s %-15s %s\n" "${NAMES[$i]}" "${STATUS[$i]}" "${DETAIL[$i]}"
  [ "${STATUS[$i]}" = "OK" ] && OK=$((OK+1))
  [ "${STATUS[$i]}" = "FAILED" ] && BAD=$((BAD+1))
done

echo
echo "  ${OK} ran, ${BAD} failed, $(( ${#NAMES[@]} - OK - BAD )) neither"
if [ "$BAD" -gt 0 ]; then
  echo
  echo "  Read the failures before booking GPU time for full runs:"
  for i in "${!NAMES[@]}"; do
    [ "${STATUS[$i]}" = "FAILED" ] && echo "    less ${LOGDIR}/${NAMES[$i]}.log"
  done
fi

echo
echo "  Per-method pace and metrics:  python scripts/compare_runs.py results/*sweep*"
echo "  Multiply the pace by 100 for the cost of a real run of that method."
