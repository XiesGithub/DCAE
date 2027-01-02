#!/usr/bin/env bash
# From the repository root: tmux new-session -d -s dcae_s01 -c "$PWD" 'bash usod/run.sh --bark'
set -eo pipefail
cd "$(dirname "$0")/.."
out=
module=usod.run
default_out=runs/usod_0067/S01
args=()
e01=false
while (($#)); do
    case "$1" in
        --e01) module=usod.e01; default_out=runs/usod_0067/E01; e01=true; shift ;;
        --s02) module=usod.s02; default_out=runs/usod_0067/S02; shift ;;
        --s03) module=usod.s02; default_out=runs/usod_0067/S03; args+=(--config usod/s03.json); shift ;;
        --s04) module=usod.s04; default_out=runs/usod_0067/S04; shift ;;
        --s05) module=usod.s05; default_out=runs/usod_0067/S05; shift ;;
        --s06) module=usod.s06; default_out=runs/usod_0067/S06; shift ;;
        --epochs-study) module=usod.epochs; default_out=runs/usod_0067/S06/epochs; shift ;;
        --out) out="${2:?missing --out directory}"; shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
out="${out:-$default_out}"
if $e01; then
    # Guard the log and lock before opening either one.
    if [[ "$module" != usod.e01 || "$(realpath -m "$out")" != "$PWD/runs/usod_0067/E01" ]]; then
        echo "E01 requires its own output directory" >&2
        exit 1
    fi
fi
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Already running in $out" >&2; exit 1; }
exec >>"$out/run.log" 2>&1
date -Is
source "${CONDA_BASE:-$HOME/anaconda3}/etc/profile.d/conda.sh"
conda activate DCAE
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:-0}" OMP_NUM_THREADS=1
if [[ "$module" == usod.s06 || "$module" == usod.epochs || "$module" == usod.e01 ]]; then
    # Choose a GPU after upstream evaluation, before importing torch.
    export CUDA_VISIBLE_DEVICES="${GPU:-auto}"
fi
if [[ "$module" == usod.e01 ]]; then
    # Avoid stranding free fragments when alternating crops and padded frames.
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi
# This environment ships a compatible NumPy wheel alongside site-packages.
if [[ -d "$CONDA_PREFIX/lib/dcae-runtime" ]]; then
    export PYTHONPATH="$CONDA_PREFIX/lib/dcae-runtime${PYTHONPATH:+:$PYTHONPATH}"
fi
exec python -u -m "$module" --out "$out" "${args[@]}"
