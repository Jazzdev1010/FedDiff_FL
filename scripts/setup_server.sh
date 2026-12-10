#!/usr/bin/env bash
# One-shot server bring-up for FedDiff.
#
# Run it ON THE SERVER, after cloning:
#
#     ssh suchi
#     git clone https://github.com/Jazzdev1010/FedDiff.git ~/FedDiff
#     cd ~/FedDiff
#     bash scripts/setup_server.sh
#
# It stops at the first real problem rather than half-building something. Every step is
# idempotent, so re-running after a fix is safe.
#
# What it does NOT do: `wandb login` (you must type your own API key) and downloading
# CIFAR-N (needs a browser or a scp from the laptop). Both are printed at the end.

set -uo pipefail

ENV_NAME=feddiff
TORCH_INDEX="https://download.pytorch.org/whl/cu124"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAILED=0

step()  { printf '\n\033[1m==> %s\033[0m\n' "$1"; }
ok()    { printf '    OK    %s\n' "$1"; }
warn()  { printf '    WARN  %s\n' "$1"; }
fail()  { printf '    FAIL  %s\n' "$1"; FAILED=1; }

# ---------------------------------------------------------------- 1. disk
step "1/8  Disk space"
AVAIL_KB=$(df -Pk "$HOME" | awk 'NR==2 {print $4}')
AVAIL_GB=$(( AVAIL_KB / 1024 / 1024 ))
echo "    free in \$HOME: ${AVAIL_GB} GB"
# torch + ray + wandb is roughly 8 GB; CIFAR + the Phase 5 dump add ~1 GB more.
if [ "$AVAIL_GB" -lt 12 ]; then
    fail "need ~12 GB free (env ~8 GB, data + dumps ~2 GB). Free space first."
else
    ok "enough room for the env, data and update dumps"
fi
quota -s 2>/dev/null | sed 's/^/    /' || true

# ---------------------------------------------------------------- 2. conda
step "2/8  Conda"
if ! command -v conda >/dev/null 2>&1; then
    fail "conda not on PATH. Try: source ~/anaconda3/etc/profile.d/conda.sh"
else
    ok "$(conda --version)"
    # The classic solver can take many minutes on conda-forge. libmamba is much faster
    # and ships with recent conda.
    if conda config --show solver 2>/dev/null | grep -q libmamba; then
        ok "libmamba solver active"
    else
        warn "classic solver — this can be slow. Speed it up with:"
        echo "          conda config --set solver libmamba"
    fi
fi
[ "$FAILED" -eq 1 ] && { echo; echo "Stopping: fix the above first."; exit 1; }

# ---------------------------------------------------------------- 3. env
step "3/8  Environment '$ENV_NAME'"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    ok "already exists — updating from environment.yml"
    conda env update -n "$ENV_NAME" -f "$REPO_DIR/environment.yml" --prune \
        || fail "conda env update failed"
else
    echo "    building (this takes several minutes — torch and ray are large)"
    conda env create -f "$REPO_DIR/environment.yml" || fail "conda env create failed"
fi
[ "$FAILED" -eq 1 ] && { echo; echo "Stopping: environment build failed."; exit 1; }

# Activate for the rest of this script.
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME" || { fail "could not activate $ENV_NAME"; exit 1; }
ok "activated: $(python --version 2>&1)"

# ---------------------------------------------------------------- 4. torch
step "4/8  PyTorch (CUDA 12.4 build)"
# Installed here rather than in environment.yml on purpose: conda hides pip behind a
# spinner, so a failed 2.5 GB download is indistinguishable from a successful one and only
# shows up later as "torch did not install". Here you see the progress bar and any error.
if python -c "import torch" 2>/dev/null; then
    ok "already installed: $(python -c 'import torch; print(torch.__version__)')"
else
    echo "    downloading ~2.5 GB - this is the slow part, output is live below"
    if ! pip install torch torchvision --index-url "$TORCH_INDEX"; then
        fail "torch install failed - read the pip error above"
    fi
fi
[ "$FAILED" -eq 1 ] && { echo; echo "Stopping: torch is required."; exit 1; }

# ---------------------------------------------------------------- 5. CUDA
# The check must import torchVISION and run a real CUDA op, not just `import torch`.
# A mismatched nvidia-* dependency set (typically nvidia-nccl-cu12 left over from an
# earlier partial install) passes `import torch` and even `torch.cuda.is_available()`,
# then fails later with:
#     undefined symbol: ncclCommResume
# Catching it here rather than at test collection is the difference between a clear
# message and a baffling one.
torch_deep_check() {
    python - <<'PYCHECK'
import sys
try:
    import torch
except Exception as exc:
    print(f"    FAIL  import torch: {type(exc).__name__}: {exc}"); sys.exit(1)
print(f"    torch {torch.__version__}  (CUDA build: {torch.version.cuda})")
try:
    import torchvision
    print(f"    torchvision {torchvision.__version__}")
except Exception as exc:
    print(f"    FAIL  import torchvision: {type(exc).__name__}: {exc}"); sys.exit(2)
if not torch.cuda.is_available():
    print("    FAIL  torch.cuda.is_available() is False - CPU-only wheel installed")
    sys.exit(1)
try:
    x = torch.randn(8, 8, device="cuda")
    _ = (x @ x).sum().item()
except Exception as exc:
    print(f"    FAIL  CUDA op: {type(exc).__name__}: {exc}"); sys.exit(2)
n = torch.cuda.device_count()
print(f"    OK    CUDA works, {n} device(s)")
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f"          [{i}] {p.name}  {p.total_memory / 1024**3:.0f} GB")
if n < 2:
    print("    WARN  expected 2x RTX 3090 - check nvidia-smi and CUDA_VISIBLE_DEVICES")
PYCHECK
}

repair_torch() {
    warn "repairing the torch stack (mismatched nvidia-* wheels)"
    echo "    removing torch, torchvision and every nvidia-* package, then reinstalling"
    pip uninstall -y torch torchvision torchaudio >/dev/null 2>&1
    # These are torch's CUDA runtime deps. A stale one is the usual cause of an
    # undefined-symbol error, and pip will not replace them unless they are gone.
    pip list --format=freeze 2>/dev/null | grep -i '^nvidia-' | cut -d= -f1 \
        | xargs -r pip uninstall -y >/dev/null 2>&1
    pip install --no-cache-dir torch torchvision --index-url "$TORCH_INDEX"
}

step "5/8  CUDA availability"
torch_deep_check
RC=$?
if [ "$RC" -eq 2 ]; then
    # exit 2 means torch imported but its CUDA libraries are inconsistent - repairable
    repair_torch
    step "5/8  CUDA availability (after repair)"
    torch_deep_check || FAILED=1
elif [ "$RC" -ne 0 ]; then
    FAILED=1
fi

# ---------------------------------------------------------------- 6. flower
step "6/8  Flower and Ray"
python - <<'PYCHECK'
import sys
try:
    import flwr, ray
except ImportError as exc:
    print(f"    FAIL  {exc}"); sys.exit(1)
print(f"    OK    flwr {flwr.__version__}, ray {ray.__version__}")
PYCHECK
[ $? -ne 0 ] && FAILED=1

# ---------------------------------------------------------------- 7. tests
step "7/8  Test suite"
cd "$REPO_DIR"
if python -m pytest tests/ -q 2>&1 | tail -5; then
    ok "tests pass (torch tests run here, unlike on the laptop)"
else
    fail "tests failed — do not run experiments until this is green"
fi

# ---------------------------------------------------------------- 8. data
step "8/8  Data and credentials"
CIFAR_N="$REPO_DIR/data/cifar_n/CIFAR-10_human.pt"
if [ -f "$CIFAR_N" ]; then
    ok "CIFAR-10N labels present"
else
    warn "CIFAR-10N labels MISSING — needed for the P2 population"
    echo "          Download from https://github.com/UCSC-REAL/cifar-10-100n"
    echo "          or copy from the laptop:"
    echo "            scp -r data/cifar_n/ suchi:~/FedDiff/data/"
fi

if [ -f "$HOME/.netrc" ] && grep -q "api.wandb.ai" "$HOME/.netrc" 2>/dev/null; then
    ok "wandb credentials found"
else
    warn "not logged in to wandb — run:  wandb login"
fi

curl -s -o /dev/null -w '' --max-time 8 https://api.wandb.ai 2>/dev/null \
    && ok "api.wandb.ai reachable (wandb_mode: online works)" \
    || warn "api.wandb.ai unreachable — set logging.wandb_mode: offline in configs"

# ---------------------------------------------------------------- summary
printf '\n\033[1m%s\033[0m\n' "-------------------------------------------------------"
if [ "$FAILED" -eq 0 ]; then
    printf '\033[1mSetup OK.\033[0m Next:\n\n'
    echo "  conda activate $ENV_NAME"
    echo "  wandb login                              # if not already"
    echo "  python scripts/wandb_check.py            # creates/verifies the project"
    echo "  python main.py --config configs/smoke.yaml   # 4-client MNIST, CPU, ~1 min"
    echo
    echo "  # then the first real run, inside tmux:"
    echo "  tmux new -s exp1"
    echo "  python main.py --config configs/cifar10n_fedavg_baseline.yaml"
else
    printf '\033[1mSetup INCOMPLETE\033[0m — fix the FAIL lines above and re-run.\n'
fi
exit "$FAILED"
