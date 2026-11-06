#!/bin/bash -l
#SBATCH --job-name=lyra2-recon
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gres=gpu:1
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=lyra2-recon-%j.log
#SBATCH --account=p_anker_lyra
# =============================================================================
#  Nur die 3D-Rekonstruktion (Gaussian Splatting) für ein schon erzeugtes Video.
#  Damit lassen sich Einstellungen vergleichen, ohne das Video neu zu generieren.
#
#  Einstellungen (NAME=wert sbatch lyra2_recon.sbatch):
#    VIDEO        Pfad zum Video (Pflicht), z. B. <Lauf>/leo-kok.mp4 oder <Lauf>/videos/leo-kok.mp4
#    CHUNKS       auto = wie lyra2_run.sbatch (über 500 Frames in Teilen, sonst ein Durchgang)
#                 1    = ein Durchgang, DA3 sieht höchstens 128 gleichmäßig verteilte Bilder
#                 2, 3, 4, … = so viele Teile zu je 128 Bildern (10 überlappend);
#                        benutzt werden Teile × 118 + 10 Bilder, gleichmäßig über das Video verteilt
#    RECON_ARGS   weitere Optionen der Lyra-Skripte, z. B.
#                   "--max_frames 561"   nur die ersten 561 Frames verwenden
#                   "--gs_down_ratio 1"  Gaussians in voller Auflösung (schärfer, 4× größer)
#    TAG          Zusatz für den Ordnernamen
#    HERKUNFT     1 = danach die Splats nach Herkunft einfärben (orange = Original, blau = generiert),
#                 siehe lyra2_herkunft.py; HERKUNFT_ARGS = weitere Optionen dafür
#
#  Beispiel:
#    VIDEO=<Workspace>/outputs/<Lauf>/leo-kok.mp4 CHUNKS=5 sbatch lyra2_recon.sbatch
#
#  Ergebnis neben dem Video:  <Video>_gs_<c5|single>[_<TAG>]_job<ID>/
#    reconstructed_scene.ply   Gaussian-Splatting-Szene
#    gs_trajectory.mp4         Kamerafahrt durch die rekonstruierte Szene
#    recon_info.txt            Einstellungen, Dauer, Status
#    herkunft/                 nur mit HERKUNFT=1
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
    SELF=${SLURM_SUBMIT_DIR:-$HOME/lyra2}/lyra2_recon.sbatch
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null || true)
    TLA=()
    [[ -n $TL && $TL != UNLIMITED ]] && TLA=(--time="$TL")
    if (( ${LYRA_RETRY:-0} < 3 )) && [[ -f $SELF ]] &&
       NEW=$(cd "$(dirname "$SELF")" && LYRA_RETRY=$(( ${LYRA_RETRY:-0} + 1 )) \
             sbatch --parsable --exclude="$EXCL" "${TLA[@]}" "$SELF"); then
      echo "Automatisch neu eingereiht als Job ${NEW%%;*} (ohne Knoten $EXCL) – siehe squeue --me." >&2
    else
      echo "Bitte selbst neu abschicken, mit: sbatch --exclude=$EXCL ${TLA[*]} lyra2_recon.sbatch" >&2
    fi
    exit 1
  fi
fi

START_DIR=$PWD
abspath() { [[ -z $1 || $1 == /* ]] && printf '%s' "$1" || printf '%s/%s' "$START_DIR" "$1"; }
VIDEO=$(abspath "${VIDEO:-}")
[[ -n $VIDEO ]] || { echo "FEHLER: VIDEO=<Pfad zum Video> angeben" >&2; exit 1; }
[[ -f $VIDEO ]] || { echo "FEHLER: Video nicht gefunden: $VIDEO" >&2; exit 1; }
VIDEO=$(readlink -f "$VIDEO")
CHUNKS=${CHUNKS:-auto}
TAG=${TAG:-}
HERKUNFT=${HERKUNFT:-0}
read -ra RA <<< "${RECON_ARGS:-}"
read -ra HKA <<< "${HERKUNFT_ARGS:-}"
[[ $CHUNKS == auto || $CHUNKS =~ ^[1-9][0-9]*$ ]] || { echo "FEHLER: CHUNKS ist auto oder eine Zahl ≥ 1" >&2; exit 1; }
[[ $HERKUNFT == 0 || $HERKUNFT == 1 ]] || { echo "FEHLER: HERKUNFT ist 0 oder 1" >&2; exit 1; }

ENV_SCRIPT=${SLURM_SUBMIT_DIR:-$HOME/lyra2}/lyra2_env.sh
[[ -f $ENV_SCRIPT ]] || ENV_SCRIPT=$HOME/lyra2/lyra2_env.sh
SCRIPT_DIR=$(cd "$(dirname "$ENV_SCRIPT")" && pwd)
if [[ $HERKUNFT == 1 && ! -f $SCRIPT_DIR/lyra2_herkunft.py ]]; then
  echo "FEHLER: $SCRIPT_DIR/lyra2_herkunft.py fehlt (für HERKUNFT=1)" >&2; exit 1
fi
# shellcheck source=lyra2_env.sh
source "$ENV_SCRIPT"

# Frames des Videos (bzw. --max_frames, falls angegeben)
NFR=$(python - "$VIDEO" <<'PY'
import sys
try:
    import cv2
    cap = cv2.VideoCapture(sys.argv[1])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
except Exception:
    n = 0
print(n)
PY
)
USE=$NFR
for i in "${!RA[@]}"; do
  [[ ${RA[$i]} == --max_frames ]] && USE=${RA[$((i + 1))]:-$NFR}
done
if [[ $CHUNKS == auto ]]; then
  if (( USE > 500 )); then CHUNKS=$(( (USE + 299) / 300 )); else CHUNKS=1; fi
fi
if (( CHUNKS > 1 )); then
  NEED=$(( CHUNKS * 128 - (CHUNKS - 1) * 10 ))
  if (( USE > 0 && USE < NEED )); then
    MAXC=$(( (USE - 10) / 118 ))
    echo "FEHLER: Für $CHUNKS Teile braucht es mindestens $NEED Frames, verwendet werden $USE. Höchstens CHUNKS=$MAXC möglich." >&2
    exit 1
  fi
  VIEWS=$NEED
  LABEL=c$CHUNKS
else
  VIEWS=$(( USE < 128 ? USE : 128 ))
  LABEL=single
fi
JOB=${SLURM_JOB_ID:-local}
SAFE_TAG=${TAG//[^A-Za-z0-9._-]/_}
OUTDIR=${VIDEO%.*}_gs_${LABEL}${SAFE_TAG:+_$SAFE_TAG}_job${JOB}
mkdir -p "$OUTDIR"
INFO=$OUTDIR/recon_info.txt
info() {
  local pad=$(( 19 - ${#1} ))
  (( pad < 1 )) && pad=1
  printf '%s%*s%s\n' "$1" "$pad" '' "$2" >> "$INFO"
}
echo "# Lyra-2.0-Rekonstruktion" > "$INFO"
info "Start:" "$(date '+%Y-%m-%d %H:%M:%S')"
info "Job-ID:" "$JOB"
info "Knoten:" "$(hostname)"
info "Video:" "$VIDEO"
if [[ $USE != "$NFR" ]]; then info "Frames im Video:" "$NFR (verwendet: $USE)"; else info "Frames im Video:" "$NFR"; fi
info "Teile:" "$CHUNKS ($LABEL), $VIEWS Bilder für DA3"
info "Optionen:" "${RECON_ARGS:-(keine)}"
[[ $HERKUNFT == 1 ]] && info "Herkunft:" "ja${HERKUNFT_ARGS:+ (Optionen: $HERKUNFT_ARGS)}"

T0=$SECONDS
RUN_TS=$(date +%Y-%m-%d_%H%M%S)
finish() {
  local rc=$? status=FEHLER mins idx
  [[ $rc -eq 0 ]] && status=OK
  mins=$(( (SECONDS - T0) / 60 ))
  info "Ende:" "$(date '+%Y-%m-%d %H:%M:%S')"
  info "Dauer:" "${mins} min"
  info "Status:" "$status (Exit-Code $rc)"
  # runs.tsv des Experiments, wenn das Video in einem Experiment liegt
  case $VIDEO in
    "$LYRA_WS"/experimente/*/outputs/*) idx=${VIDEO%%/outputs/*}/outputs/runs.tsv ;;
    *) idx=$LYRA_WS/outputs/runs.tsv ;;
  esac
  [[ -f $idx ]] || printf 'zeitstempel\tjob\tmodus\tqualitaet\tbild\tprompt\ttag\tstatus\tminuten\tordner\n' > "$idx"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$RUN_TS" "$JOB" "recon-$LABEL" "-" "$(basename "$VIDEO")" \
    "-" "${TAG:--}" "$status" "$mins" "$OUTDIR" >> "$idx"
}
trap finish EXIT
trap 'exit 143' TERM

if (( CHUNKS > 1 )); then
  CMD=(python -m lyra_2._src.inference.vipe_da3_chunked_gs_recon --input_video_path "$VIDEO" --output_dir "$OUTDIR"
       --force --num_chunks "$CHUNKS" --chunk_size 128 --chunk_overlap 10 "${RA[@]}")
else
  CMD=(python -m lyra_2._src.inference.vipe_da3_gs_recon --input_video_path "$VIDEO" --output_dir "$OUTDIR"
       --force "${RA[@]}")
fi
info "Befehl:" "${CMD[*]}"
echo "Rekonstruktion: $LABEL, $VIEWS Bilder aus $USE Frames -> $OUTDIR"
"${CMD[@]}" 2>&1 | tee -a "$OUTDIR/recon.log"

if [[ $HERKUNFT == 1 ]]; then
  HK=(python "$SCRIPT_DIR/lyra2_herkunft.py" "$OUTDIR" --video "$VIDEO" "${HKA[@]}")
  info "Befehl:" "${HK[*]}"
  if "${HK[@]}" 2>&1 | tee -a "$OUTDIR/recon.log"; then
    info "Herkunft:" "$OUTDIR/herkunft/"
  else
    info "Herkunft:" "FEHLER – siehe recon.log"
    echo "Hinweis: Herkunft der Splats fehlgeschlagen – nachholen mit: REKON=$OUTDIR sbatch lyra2_herkunft.sbatch" >&2
  fi
fi

echo
echo "Fertig: $OUTDIR"
ls -l "$OUTDIR"
echo "Auf den Laptop holen (dort ausführen):"
echo "  scp -r capella:$OUTDIR ."
