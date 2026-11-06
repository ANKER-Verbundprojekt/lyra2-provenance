#!/bin/bash -l
#SBATCH --job-name=lyra2-install
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gres=gpu:1
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --output=lyra2-install-%j.log
#SBATCH --account=p_anker_lyra
# =============================================================================
#  Lyra 2.0 auf dem ZIH-Cluster Capella installieren
#  (Miniforge/conda im Workspace lyra2, Ablauf nach der offiziellen INSTALL.md)
#
#  Als Batch-Job:   cd ~/lyra2 && sbatch lyra2_install.sbatch
#                   squeue --me   und   tail -f ~/lyra2/lyra2-install-<JobID>.log
#  Interaktiv:      in einem srun-Job auf einem Rechenknoten
#                   bash ~/lyra2/lyra2_install.sbatch
#
#  Bereits vorhandene Teile (z. B. von Hand installiert) werden erkannt und nicht
#  gelöscht: Miniforge, das geklonte Repository und ein vollständiges Environment.
#
#  Abweichungen von INSTALL.md (Fixes aus einem Praxistest mit Lyra 2.0):
#   - transformer_engine auf 2.8.0 festgelegt (neuere bauen nicht gegen torch 2.7.1)
#   - huggingface-hub zurück auf 0.35.3 (MoGe zieht sonst 1.x), gdown < 6
#   - NVTX-Header zusätzlich im CPATH
#   - Repository per HTTPS statt SSH (auf dem Cluster gibt es keinen GitHub-Key)
#
#  Fortsetzbar: Jeder fertige Schritt legt eine Marke in <Workspace>/.install_done/
#  ab. Bricht etwas ab: Ursache beheben und erneut abschicken – Erledigtes wird
#  übersprungen. Einen Schritt wiederholen: seine Marke löschen.
#
#  Capella lässt keine reinen CPU-Jobs zu, deshalb belegt auch dieser Job eine
#  GPU (rechne mit 1–3 GPU-Stunden).
# =============================================================================
set -eo pipefail

TE_VERSION=2.8.0
HUB_VERSION=0.35.3
FLASH_ATTN_VERSION=2.6.3

ENV_SCRIPT=${SLURM_SUBMIT_DIR:-$HOME/lyra2}/lyra2_env.sh
[[ -f $ENV_SCRIPT ]] || ENV_SCRIPT=$HOME/lyra2/lyra2_env.sh
load_env() {
  # shellcheck source=lyra2_env.sh
  source "$ENV_SCRIPT"
}

export PIP_PROGRESS_BAR=off
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "Job ${SLURM_JOB_ID:-?} auf $(hostname), Start: $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
load_env
echo "Workspace: $LYRA_WS"

MARK=$LYRA_WS/.install_done
mkdir -p "$MARK" "$LYRA_WS/code" "$LYRA_WS/inputs" "$LYRA_WS/outputs"

step() {
  local name=$1
  if [[ -f $MARK/$name ]]; then
    echo "=== $name: schon erledigt, übersprungen"
    return 0
  fi
  echo "=== $name: Start $(date +%T)"
  "$name"
  touch "$MARK/$name"
  echo "=== $name: fertig $(date +%T)"
}

# --- Schritte ------------------------------------------------------------------

s01_miniforge() {
  if [[ -x $LYRA_CONDA/bin/conda ]]; then
    echo "Miniforge ist schon installiert."
    return 0
  fi
  local installer=$LYRA_WS/Miniforge3.sh
  curl -fsSL -o "$installer" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$installer" -b -u -p "$LYRA_CONDA"
  rm -f "$installer"
}

s02_clone() {
  if [[ -f $LYRA_ROOT/requirements.txt ]]; then
    echo "Repository ist schon da, wird nicht neu geklont."
  else
    if [[ -e $LYRA_REPO ]]; then
      if [[ -e $LYRA_ROOT/checkpoints ]]; then
        echo "FEHLER: $LYRA_REPO ist unvollständig, enthält aber Checkpoints – bitte von Hand prüfen." >&2
        return 1
      fi
      rm -rf "${LYRA_REPO:?}"   # Rest eines abgebrochenen Klons
    fi
    git -c "url.https://github.com/.insteadOf=git@github.com:" \
      clone --recursive https://github.com/nv-tlabs/lyra.git "$LYRA_REPO"
  fi
  git -C "$LYRA_REPO" log -1 --format='Lyra-Commit: %h vom %cs' || true
}

s03_conda_env() {
  # Immer mit vollem Pfad (-p): Das ZIH legt Environments sonst nach /tmp
  local env=$LYRA_ENV
  if [[ -x $env/bin/python && -x $env/bin/nvcc && -x $env/bin/x86_64-conda-linux-gnu-gcc ]]; then
    echo "Environment lyra2 ist schon vollständig da."
    return 0
  fi
  conda remove -y -p "$env" --all >/dev/null 2>&1 || true
  conda create -y -p "$env" -c conda-forge \
    python=3.10 pip cmake ninja libgl ffmpeg packaging git
  conda install -y -p "$env" -c conda-forge gcc=13.3.0 gxx=13.3.0 eigen zlib
  conda install -y -p "$env" -c nvidia/label/cuda-12.8.0 cuda
}

s04_torch() {
  pip install torch==2.7.1 torchvision==0.22.1 \
    --extra-index-url https://download.pytorch.org/whl/cu128
}

s05_python_deps() {
  cd "$LYRA_ROOT"
  pip install --no-deps -r requirements.txt
  pip install "git+https://github.com/microsoft/MoGe.git"
  pip install pybind11
  pip install --no-build-isolation "transformer_engine[pytorch]==${TE_VERSION}"
  # transformer_engine sucht cuda_runtime unter dem Namen cudart
  ln -sfn "$LYRA_SITE/nvidia/cuda_runtime" "$LYRA_SITE/nvidia/cudart"
}

s06_flash_attn() {
  echo "(flash-attn wird aus dem Quellcode gebaut. Das dauert, das Log steht dabei lange still.)"
  pip install --no-build-isolation --no-binary :all: "flash-attn==${FLASH_ATTN_VERSION}"
}

s07_extensions() {
  cd "$LYRA_ROOT"
  USE_SYSTEM_EIGEN=1 pip install --no-build-isolation -e 'lyra_2/_src/inference/vipe'
  pip install --no-build-isolation -e 'lyra_2/_src/inference/depth_anything_3[gs]'
  # Versionskonflikte aus dem Praxistest auflösen
  pip install "huggingface-hub==${HUB_VERSION}" "gdown<6"
  pip check || echo "(pip check meldet Konflikte – erst mal nur zur Info)"
}

verify() {
  echo "=== Verify: Start $(date +%T)"
  cd "$LYRA_ROOT"
  python - <<'PY'
import torch, flash_attn, transformer_engine.pytorch, vipe_ext, depth_anything_3.api, moge.model.v1
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))
print("flash_attn", flash_attn.__version__)
print("all imports OK")
PY
  python -m lyra_2._src.inference.lyra2_zoomgs_inference --help >/dev/null
  python -m lyra_2._src.inference.vipe_da3_gs_recon --help >/dev/null
  echo "=== Verify: OK"
}

s08_checkpoints() {
  cd "$LYRA_ROOT"
  if ! python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="nvidia/Lyra-2.0", allow_patterns=["checkpoints/*"],
                  local_dir=".", max_workers=8)
PY
  then
    echo "FEHLER beim Download. Token in ~/.hf_token? Lizenz auf https://huggingface.co/nvidia/Lyra-2.0 akzeptiert?" >&2
    return 1
  fi
  echo "Checkpoint-Dateien: $(find checkpoints -type f | wc -l)"
}

# --- Ablauf ----------------------------------------------------------------------

step s01_miniforge
load_env                 # conda verfügbar machen
step s02_clone
step s03_conda_env
load_env                 # Environment lyra2 aktivieren
if [[ ${CONDA_PREFIX:-} != "$LYRA_ENV" ]]; then
  echo "FEHLER: conda-Environment $LYRA_ENV ist nicht aktiv (aktiv: ${CONDA_PREFIX:-keins})." >&2
  exit 1
fi
step s04_torch
step s05_python_deps
step s06_flash_attn
step s07_extensions
verify
step s08_checkpoints

echo
echo "Fertig: $(date)"
echo "Lyra 2 liegt in $LYRA_ROOT"
echo "Testlauf starten:  cd ~/lyra2 && sbatch lyra2_run.sbatch"
