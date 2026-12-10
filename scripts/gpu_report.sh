#!/usr/bin/env bash
# What can this server actually run, and is anyone else on it?
#
#     bash scripts/gpu_report.sh          # snapshot + 30s utilisation sample
#     bash scripts/gpu_report.sh 120      # sample for 120 seconds instead
#
# The number that matters is not "how many GPUs" but "am I compute-bound".
# Once the cards are saturated, launching more concurrent runs does not increase
# throughput - each run just gets slower by the same factor. The utilisation sample
# below is what tells you which side of that line you are on.

set -u
SECONDS_TO_SAMPLE="${1:-30}"

# Memory a single 100-client FedDiff run needs, measured on the DILab server:
# ~890 MB for the driver process plus ~750 MB per Ray actor, at 10 concurrent actors
# (num_gpus_per_client 0.2, five per card).
MB_PER_RUN=8400

echo "==================================================================="
echo " GPU INVENTORY"
echo "==================================================================="
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu \
           --format=csv,noheader,nounits |
while IFS=, read -r idx name total used free util temp; do
  printf "  GPU %s  %-24s  %6s / %6s MiB used   util %3s%%   %s C\n" \
         "$idx" "$(echo "$name" | xargs)" "$(echo "$used" | xargs)" \
         "$(echo "$total" | xargs)" "$(echo "$util" | xargs)" "$(echo "$temp" | xargs)"
done

TOTAL_FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
             awk '{s+=$1} END {print s}')
echo
echo "  free across all cards: ${TOTAL_FREE} MiB"
echo "  a 100-client run needs about ${MB_PER_RUN} MiB"
echo "  -> memory allows roughly $((TOTAL_FREE / MB_PER_RUN)) more concurrent run(s)"
echo "     (memory only; see the utilisation sample below for whether that HELPS)"

echo
echo "==================================================================="
echo " WHO ELSE IS ON THE CARDS"
echo "==================================================================="
OTHERS=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)
if [ -z "$OTHERS" ]; then
  echo "  no compute processes - the cards are idle"
else
  echo "  pid        memory     user     command"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
  while IFS=, read -r pid mem; do
    pid=$(echo "$pid" | xargs)
    owner=$(ps -o user= -p "$pid" 2>/dev/null | xargs)
    cmd=$(ps -o comm= -p "$pid" 2>/dev/null | xargs)
    printf "  %-10s %6s MiB  %-8s %s\n" "$pid" "$(echo "$mem" | xargs)" "${owner:-?}" "${cmd:-?}"
  done
  echo
  echo "  Anything not owned by you is someone else's work. Check before you fill"
  echo "  the cards - a shared server is shared."
fi

echo
echo "==================================================================="
echo " UTILISATION over ${SECONDS_TO_SAMPLE}s (are the cards actually busy?)"
echo "==================================================================="
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits \
           -l 1 -f /tmp/gpu_sample_$$.csv &
SAMPLER=$!
sleep "$SECONDS_TO_SAMPLE"
kill "$SAMPLER" 2>/dev/null
wait "$SAMPLER" 2>/dev/null

awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); sum[$1]+=$2; n[$1]++;
          if ($2+0 > max[$1]) max[$1]=$2; if ($2+0 < 5) idle[$1]++}
     END {for (g in sum)
            printf "  GPU %s   mean %5.1f%%   peak %3d%%   idle-ish %3d%% of samples\n",
                   g, sum[g]/n[g], max[g], 100*idle[g]/n[g]}' \
    /tmp/gpu_sample_$$.csv | sort
MEAN=$(awk -F, '{gsub(/ /,"",$2); s+=$2; n++} END {if (n) printf "%.0f", s/n; else print 0}' \
       /tmp/gpu_sample_$$.csv)
rm -f /tmp/gpu_sample_$$.csv

echo
echo "  reading:"
if [ "$MEAN" -ge 80 ]; then
  echo "    ~${MEAN}% mean - COMPUTE BOUND. More concurrent runs will not finish sooner;"
  echo "    they will each slow down proportionally. Run them in sequence."
elif [ "$MEAN" -ge 30 ]; then
  echo "    ~${MEAN}% mean - partly loaded. One more concurrent run will probably"
  echo "    increase total throughput; a third likely will not."
else
  echo "    ~${MEAN}% mean - the cards are NOT the bottleneck. Either little is running,"
  echo "    or the work is stalling elsewhere: dataloader workers, the server-side"
  echo "    probe (which runs 100 sequential forward passes on the driver while every"
  echo "    Ray actor sits idle), or Ray scheduling. Adding runs will help throughput"
  echo "    here, and so would raising data.num_workers."
fi
echo
echo "  Sample this WHILE a run is going, or it measures nothing."
