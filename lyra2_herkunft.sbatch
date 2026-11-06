#!/bin/bash -l
#SBATCH --job-name=lyra2-herkunft
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=lyra2-herkunft-%j.log
#SBATCH --account=p_anker_lyra
# =============================================================================
#  Herkunft der Gaussian Splats einer schon fertigen 3D-Szene:
#  orange = aus dem Originalbild, blau = von Lyra erzeugt (siehe lyra2_herkunft.py)
#
#  Einstellungen (NAME=wert sbatch lyra2_herkunft.sbatch):
#    REKON          Rekonstruktionsordner (Pflicht), z. B. <Lauf>/videos/leo-kok_gs_ours
#    VIDEO          Video, aus dem rekonstruiert wurde (Standard: wird gesucht)
#    HERKUNFT_ARGS  Optionen für lyra2_herkunft.py, z. B.
#                     "--toleranz 0.1"       großzügiger beim Tiefentest
#                     "--teilen"             zusätzlich nur_original.ply und nur_generiert.ply
#                     "--farbe detail"       Original-Splats je nach Detailanteil von orange nach blau
#                     "--original-frames 0"  Frame des Originalbildes, falls er nicht gefunden wird
#
#  Beispiele:
#    REKON=<Lauf>/videos/leo-kok_gs_ours sbatch lyra2_herkunft.sbatch
#    REKON=<älterer traj-Lauf>/leo-kok_gs_chunked HERKUNFT_ARGS="--original-frames 0" sbatch lyra2_herkunft.sbatch
#
#  Ergebnis: <REKON>/herkunft/  (reconstructed_scene_herkunft.ply, Videos, herkunft_splats.json, herkunft.log)
# =============================================================================
set -eo pipefail

# ---- Knoten prüfen (wie in lyra2_run.sbatch) -------------------------------------
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  NODE=${SLURMD_NODENAME:-$(hostname -s)}
  echo "Knoten: $NODE"
  WS_ROOT=${LYRA_DATA_ROOT:-/data}/${LYRA_FS:-cat}/ws
  if ! timeout 60 ls -d "$WS_ROOT" >/dev/null 2>&1; then
    echo "FEHLER: $WS_ROOT ist auf Knoten $NODE nicht erreichbar – ein Problem dieses Knotens, nicht deines Workspaces." >&2
    PREV=$(scontrol show job -o "$SLURM_JOB_ID" 2>/dev/null | grep -o 'ExcNodeList=[^ ]*' | cut -d= -f2 || true)
    [[ $PREV == "(null)" ]] && PREV=""
    EXCL=${PREV:+$PREV,}$NODE
    SELF=${SLURM_SUBMIT_DIR:-$HOME/lyra2}/lyra2_herkunft.sbatch
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null || true)
    TLA=()
    [[ -n $TL && $TL != UNLIMITED ]] && TLA=(--time="$TL")
    if (( ${LYRA_RETRY:-0} < 3 )) && [[ -f $SELF ]] &&
       NEW=$(cd "$(dirname "$SELF")" && LYRA_RETRY=$(( ${LYRA_RETRY:-0} + 1 )) \
             sbatch --parsable --exclude="$EXCL" "${TLA[@]}" "$SELF"); then
      echo "Automatisch neu eingereiht als Job ${NEW%%;*} (ohne Knoten $EXCL) – siehe squeue --me." >&2
    else
      echo "Bitte selbst neu abschicken, mit: sbatch --exclude=$EXCL ${TLA[*]} lyra2_herkunft.sbatch" >&2
    fi
    exit 1
  fi
fi

START_DIR=$PWD
abspath() { [[ -z $1 || $1 == /* ]] && printf '%s' "$1" || printf '%s/%s' "$START_DIR" "$1"; }
REKON=$(abspath "${REKON:-}")
VIDEO=$(abspath "${VIDEO:-}")
read -ra HKA <<< "${HERKUNFT_ARGS:-}"
[[ -n $REKON ]] || { echo "FEHLER: REKON=<Rekonstruktionsordner> angeben" >&2; exit 1; }
[[ -f $REKON/reconstructed_scene.ply && -f $REKON/cameras.npz ]] || {
  echo "FEHLER: $REKON enthält keine reconstructed_scene.ply und cameras.npz" >&2; exit 1; }
[[ -z $VIDEO || -f $VIDEO ]] || { echo "FEHLER: Video nicht gefunden: $VIDEO" >&2; exit 1; }
REKON=$(readlink -f "$REKON")

ENV_SCRIPT=${SLURM_SUBMIT_DIR:-$HOME/lyra2}/lyra2_env.sh
[[ -f $ENV_SCRIPT ]] || ENV_SCRIPT=$HOME/lyra2/lyra2_env.sh
SCRIPT_DIR=$(cd "$(dirname "$ENV_SCRIPT")" && pwd)
[[ -f $SCRIPT_DIR/lyra2_herkunft.py ]] || { echo "FEHLER: $SCRIPT_DIR/lyra2_herkunft.py fehlt" >&2; exit 1; }
# shellcheck source=lyra2_env.sh
source "$ENV_SCRIPT"

ARGS=("$REKON")
[[ -n $VIDEO ]] && ARGS+=(--video "$VIDEO")
mkdir -p "$REKON/herkunft"
echo "Herkunft der Splats: $REKON ${HERKUNFT_ARGS:+(Optionen: $HERKUNFT_ARGS)}"
python "$SCRIPT_DIR/lyra2_herkunft.py" "${ARGS[@]}" "${HKA[@]}" 2>&1 | tee "$REKON/herkunft/herkunft.log"

echo
echo "Fertig: $REKON/herkunft"
ls -l "$REKON/herkunft"
echo "Auf den Laptop holen (dort ausführen):"
echo "  scp -r capella:$REKON/herkunft ."
