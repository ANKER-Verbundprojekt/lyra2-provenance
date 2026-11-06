# shellcheck shell=bash
# =============================================================================
#  lyra2_env.sh – Umgebung für Lyra 2.0 auf dem ZIH-Cluster Capella
#
#  Laden (nicht ausführen):   source ~/lyra2/lyra2_env.sh
#
#  Was das Skript macht:
#   - findet deinen Workspace "lyra2" auf dem Dateisystem cat
#   - leitet Caches (pip, Hugging Face, Torch) in den Workspace um,
#     damit dein 50-GB-Home nicht vollläuft
#   - lädt Miniforge/conda (ohne "conda init", wie vom ZIH empfohlen) und
#     aktiviert das Environment "lyra2", sobald es existiert
#   - wechselt ins Verzeichnis Lyra-2
#
#  Anderer Workspace-Name:   LYRA_WS_NAME=meinname source ~/lyra2/lyra2_env.sh
#  Anderes Dateisystem:      LYRA_FS=horse source ~/lyra2/lyra2_env.sh
#
#  Workspaces auf cat leben 30 Tage und lassen sich 2-mal verlängern
#  (ws_extend -F cat lyra2 30). Danach: neuen Workspace gleichen Namens
#  anlegen und lyra2_install.sbatch erneut abschicken.
# =============================================================================

LYRA_FS=${LYRA_FS:-cat}

# Nur per "source" sinnvoll – beim direkten Ausführen kurz erklären und beenden
if ! (return 0 2>/dev/null); then
  echo "Bitte laden statt ausführen:  source ${BASH_SOURCE[0]}" >&2
  exit 1
fi

# Shell-Optionen des Aufrufers merken (über $-, nicht über eine Subshell – dort
# wäre -e schon abgeschaltet); die conda-Skripte vertragen kein -e/-u
_lyra_saved_flags=$-
set +eu

_lyra_env_main() {
  local ws_name=${LYRA_WS_NAME:-lyra2}

  local days=100
  [[ $LYRA_FS == cat ]] && days=30

  # Workspace-Pfad aus dieser Shell wiederverwenden, sonst mit ws_find suchen.
  # Bei aktivem conda-Environment ohne dessen Pfade, damit ws_find nicht mit
  # dem conda-Python läuft.
  if ! [[ -n ${LYRA_WS:-} && -d $LYRA_WS && $LYRA_WS == */"$LYRA_FS"/* && $LYRA_WS == *-"$ws_name" ]]; then
    if [[ -n ${CONDA_PREFIX:-} ]]; then
      LYRA_WS=$(PATH=${PATH//"$CONDA_PREFIX/bin:"/}; unset LD_LIBRARY_PATH PYTHONPATH
                ws_find -F "$LYRA_FS" "$ws_name" 2>/dev/null)
    else
      LYRA_WS=$(ws_find -F "$LYRA_FS" "$ws_name" 2>/dev/null)
    fi
    # ws_find kennt den Workspace nicht, das Verzeichnis existiert aber
    # (z. B. Probleme mit der Workspace-Datenbank auf einem Knoten)
    local guess=/data/$LYRA_FS/ws/$USER-$ws_name
    if [[ -z $LYRA_WS && -d $guess && -O $guess ]]; then
      LYRA_WS=$guess
      echo "Hinweis: ws_find findet '$ws_name' hier nicht, nehme $guess." >&2
      echo "         Auf einem Login-Knoten mit 'ws_list -F $LYRA_FS' prüfen, ob der Workspace dort eingetragen ist." >&2
    fi
  fi
  if [[ -z $LYRA_WS || ! -d $LYRA_WS ]]; then
    echo "FEHLER: Workspace '$ws_name' auf $LYRA_FS nicht gefunden. Anlegen mit:" >&2
    echo "  ws_allocate --filesystem $LYRA_FS --name $ws_name --duration $days --reminder 14 --mailaddress <deine.adresse>" >&2
    return 1
  fi
  export LYRA_FS LYRA_WS
  export LYRA_CONDA=$LYRA_WS/miniforge3
  export LYRA_ENV=$LYRA_CONDA/envs/lyra2
  export LYRA_REPO=$LYRA_WS/code/lyra
  export LYRA_ROOT=$LYRA_REPO/Lyra-2
  # Das ZIH stellt conda so ein, dass Environments in /tmp des Knotens landen
  # (nach dem Job weg) – hier den Workspace an die erste Stelle setzen
  export CONDA_ENVS_DIRS=$LYRA_CONDA/envs

  # Caches in den Workspace statt ins Home
  export XDG_CACHE_HOME=$LYRA_WS/.cache
  export PIP_CACHE_DIR=$XDG_CACHE_HOME/pip
  export HF_HOME=$XDG_CACHE_HOME/huggingface
  export TORCH_HOME=$XDG_CACHE_HOME/torch
  export TORCH_EXTENSIONS_DIR=$XDG_CACHE_HOME/torch_extensions
  export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
  mkdir -p "$XDG_CACHE_HOME"

  # Hugging-Face-Token (optional) aus ~/.hf_token
  if [[ -r $HOME/.hf_token ]]; then
    HF_TOKEN=$(<"$HOME/.hf_token")
    export HF_TOKEN
  fi

  # pip verweigert auf den ZIH-Systemen Installationen ohne aktives venv.
  # Ein conda-Environment zählt für pip nicht als venv – hier bewusst freigeben.
  export PIP_REQUIRE_VIRTUALENV=false
  # Keine Pakete aus ~/.local oder aus geladenen Modulen einmischen
  export PYTHONNOUSERSITE=1
  unset PYTHONHOME

  if [[ -f $LYRA_CONDA/etc/profile.d/conda.sh ]]; then
    module purge >/dev/null 2>&1
    # shellcheck disable=SC1091
    source "$LYRA_CONDA/etc/profile.d/conda.sh"
    if [[ -d $LYRA_ENV ]]; then
      conda activate "$LYRA_ENV" || return 1
      local site=$CONDA_PREFIX/lib/python3.10/site-packages
      export LYRA_SITE=$site
      export CUDA_HOME=$CONDA_PREFIX
      export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$site/torch/lib:$site/nvidia/cuda_runtime/lib:$site/nvidia/cudnn/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      # Für das Bauen der CUDA-Erweiterungen (transformer_engine, flash-attn, vipe, ...)
      export CPATH="$CUDA_HOME/include:$site/nvidia/cudnn/include:$site/nvidia/nccl/include:$site/nvidia/nvtx/include${CPATH:+:$CPATH}"
      export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
      export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
      export MAX_JOBS=${SLURM_CPUS_PER_TASK:-4}
    fi
  fi

  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  # Auf den Capella-Knoten findet der Linker zusätzlich eine System-libcudart.so.13.
  # Das in Transformer Engine 2.8 eingebaute cudnn-frontend bricht dann im
  # cuDNN-Attention-Backend ab ("Multiple libcudart libraries found").
  # Abhilfe: Attention über flash-attn statt über cuDNN rechnen lassen.
  export NVTE_FUSED_ATTN=0
  export PYTHONUNBUFFERED=1
  export PYTHONPATH=$LYRA_ROOT
  if [[ -d $LYRA_ROOT ]]; then
    cd "$LYRA_ROOT" || return 1
  fi
  return 0
}

_lyra_env_main
_lyra_rc=$?
[[ $_lyra_saved_flags == *e* ]] && set -e
[[ $_lyra_saved_flags == *u* ]] && set -u
unset -f _lyra_env_main
unset _lyra_saved_flags
return "$_lyra_rc"
