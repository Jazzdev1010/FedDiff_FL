#!/usr/bin/env bash
# Server inventory for FedDiff. Run once after logging in, and paste the output back.
#
#   ssh suchi 'bash -s' < scripts/verify_server.sh
#   # or, on the server:
#   bash scripts/verify_server.sh
#
# Two answers change the plan (PROGRESS.json unverified_facts):
#   * disk quota   -> bounds the Phase 5 update dump
#   * outbound net -> decides whether datasets/packages download here or get scp'd up,
#                     and whether wandb runs online or offline (D-026)

set -u

line() { printf '\n=== %s %s\n' "$1" "$(printf '=%.0s' $(seq 1 $((60 - ${#1}))))"; }

line "GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
               --format=csv 2>/dev/null
    echo "-- resident processes --"
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv 2>/dev/null \
        || echo "(none)"
else
    echo "nvidia-smi NOT FOUND"
fi

line "CPU / RAM"
echo "logical cores: $(nproc 2>/dev/null || echo '?')"
free -g 2>/dev/null || echo "free unavailable"

line "DISK"
df -h "$HOME" 2>/dev/null
echo "-- quota --"
quota -s 2>/dev/null || echo "(no quota command, or no quota set)"
echo "-- home usage --"
du -sh "$HOME" 2>/dev/null | tail -1

line "PYTHON / CONDA"
python3 --version 2>&1
for tool in conda mamba micromamba; do
    path=$(command -v "$tool" 2>/dev/null) && echo "$tool: $path"
done
echo "envs:"
conda env list 2>/dev/null || echo "(conda not on PATH)"

line "OUTBOUND INTERNET"
for url in https://pypi.org https://api.wandb.ai https://download.pytorch.org; do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 8 "$url" 2>/dev/null)
    if [ "${code:-000}" = "000" ]; then
        echo "$url  -> UNREACHABLE"
    else
        echo "$url  -> HTTP $code"
    fi
done

line "SCHEDULER"
if command -v sinfo >/dev/null 2>&1; then
    sinfo 2>/dev/null
    echo "-- queue --"; squeue -u "$(whoami)" 2>/dev/null
else
    echo "no SLURM (free-for-all GPU access; check nvidia-smi before launching)"
fi

line "FEDDIFF ENV"
if [ -d "$HOME/FedDiff" ]; then
    echo "repo present: $HOME/FedDiff"
    git -C "$HOME/FedDiff" log --oneline -1 2>/dev/null || echo "(not a git repo)"
else
    echo "repo NOT cloned yet -> git clone https://github.com/Jazzdev1010/FedDiff.git ~/FedDiff"
fi

if command -v conda >/dev/null 2>&1 && conda env list 2>/dev/null | grep -q '^feddiff'; then
    echo "-- torch / CUDA check --"
    conda run -n feddiff python -c \
"import torch;print('torch', torch.__version__);print('cuda available', torch.cuda.is_available());print('devices', torch.cuda.device_count())" 2>&1 \
        | grep -v '^$'
else
    echo "feddiff env not built yet -> conda env create -f environment.yml"
fi

line "DATA"
for f in "$HOME/FedDiff/data/cifar_n/CIFAR-10_human.pt" \
         "$HOME/FedDiff/data/cifar_n/CIFAR-100_human.pt"; do
    [ -f "$f" ] && echo "present: $f" || echo "MISSING: $f"
done

printf '\n=== done %s\n' "$(printf '=%.0s' $(seq 1 55))"
