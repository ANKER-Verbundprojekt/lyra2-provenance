#!/bin/bash -l
#SBATCH --job-name=lyra2-run
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --gres=gpu:1
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=lyra2-run-%j.log
#SBATCH --account=p_anker_lyra
# =============================================================================
#  Lyra 2.0: Bild -> Video -> 3D-Gaussian-Splatting-Szene (.ply)
#
#  Einstellungen als Variablen vor dem Befehl (NAME=wert sbatch lyra2_run.sbatch):
#    MODE              zoom = Lyras Vor- und Zurückfahrt (Standard)
#                      traj = eigene Kamerafahrt (Standard: "rein rein schwenk rein raus", siehe make_trajectory.py)
#    IMAGE             Pfad zum Bild (Standard: Lyra-Beispielbild 04)
#    PROMPT_FILE       Beschreibung als .txt (traj auch .json mit Prompt pro Abschnitt)
#                      Standard: <Bildname>.txt neben dem Bild; eine leere .txt = Lauf ganz ohne Text
#    QUALITY           fast (Standard, DMD, ca. 35 s pro 80 Frames) | full (beste Qualität, ca. 6–9 min pro 80 Frames)
#    NEG_PROMPT_FILE   Negativ-Prompt als .txt – wirkt nur bei QUALITY=full
#                      Standard: negativ_prompt.txt neben diesem Skript (falls vorhanden)
#                      NEG_PROMPT_FILE=lyra: Lyras eigener (leerer) Negativ-Prompt
#    TRAJ              traj: vorhandene trajectory.npz wiederverwenden (leer = neu erzeugen)
#    TRAJ_ARGS         traj: Optionen für make_trajectory.py, z. B. "--sequence rein schwenk raus --turn-deg 30"
#    CHUNK_PROMPTS     traj: 1 = Prompt pro Abschnitt mit Bewegungssatz (Standard), 0 = ein Prompt für alles
#    ZOOM_IN           zoom: Strecke hinein als Vielfaches der center_depth (Standard 0.5)
#    ZOOM_IN_FRAMES    zoom: Frames für die Fahrt hinein (Standard 81; erlaubt 81, 161, 241, …)
#    ZOOM_OUT          zoom: Strecke hinaus (Standard: fast 1.0, full 1.5)
#    ZOOM_OUT_FRAMES   zoom: Frames für die Fahrt hinaus (Standard: fast 81, full 241)
#    ZOOM_BODEN        zoom: auto = parallel zum geschätzten Boden fahren (Standard),
#                      aus = entlang der Blickachse wie Lyra, X,Y = auf diesen Bildpunkt zu
#                      (Pixel im 832×480-Bild, z. B. der Fluchtpunkt; lyra2_serie.sh: pro Bild aus fluchtpunkte.txt)
#    ZOOM_LORA_WEIGHTS zoom: Stärke der Lyra-LoRAs realism_boost und detail_enhancer
#                      (Standard "0 0" = aus; Lyras Voreinstellung wäre "0.4 0.4")
#    EXTRA_ARGS        weitere Lyra-Argumente, z. B. "--guidance 6"
#    RECON_CHUNKS      3D: auto (über 500 Frames in Teilen, sonst ein Durchgang) | 1 | 2, 3, …
#    RECON_ARGS        3D: weitere Optionen, z. B. "--max_frames 561" (Rekonstruktion allein: lyra2_recon.sbatch)
#    SEED              Zufallsstartwert (Standard 1)
#    TAG               kurzer Zusatz für den Ordnernamen, z. B. promptB
#    EXPERIMENT        Name eines Experiments, z. B. herkunft: Ergebnisse dann getrennt unter
#                      <Workspace>/experimente/<Name>/outputs/ (eigene runs.tsv); IMAGE/PROMPT_FILE ohne
#                      Pfad werden auch in <Workspace>/experimente/<Name>/inputs/ gesucht
#    HERKUNFT          1 = für jeden Frame und jeden Gaussian Splat festhalten, ob er aus dem Originalbild
#                      stammt (orange) oder von Lyra erzeugt wurde (blau), siehe lyra2_herkunft.py
#    HERKUNFT_ARGS     weitere Optionen für lyra2_herkunft.py, z. B. "--toleranz 0.1 --teilen"
#    AUSGABE           fester Ergebnisordner statt <Zeitstempel>_…_job<ID> (darf noch nicht existieren
#                      oder muss leer sein)
#    SAMMELN           Ordner, in den die wichtigsten Ergebnisse zusätzlich kommen, als Hardlink (kein
#                      zusätzlicher Platz): <Bild>[_<TAG>]_video.mp4, _szene.ply, _herkunft_frames.mp4, …
#    UEBERSICHT        .tsv-Datei, an die am Ende eine Zeile mit dem Status angehängt wird
#                      (AUSGABE, SAMMELN und UEBERSICHT setzt lyra2_serie.sh für Bildserien)
#    (weiterhin möglich: INPUT_DIR + SAMPLE_ID statt IMAGE)
#
#  Beispiele (auf dem Login-Knoten, im Ordner ~/lyra2):
#    sbatch lyra2_run.sbatch                                       # Beispielbild 04, fast
#    MODE=traj IMAGE=... PROMPT_FILE=... sbatch lyra2_run.sbatch   # Standardfahrt, fast
#    MODE=traj IMAGE=... PROMPT_FILE=... QUALITY=full sbatch lyra2_run.sbatch
#    EXPERIMENT=herkunft HERKUNFT=1 IMAGE=leo-kok.png PROMPT_FILE=leo-kok_zoom.txt sbatch lyra2_run.sbatch
#  In einem laufenden interaktiven Job dasselbe mit bash statt sbatch:
#    MODE=traj IMAGE=... QUALITY=fast bash ~/lyra2/lyra2_run.sbatch
#
#  Jeder Lauf bekommt einen eigenen Ordner mit Zeitstempel (oder den aus AUSGABE):
#    <Workspace>/outputs/<JJJJ-MM-TT_HHMMSS>_<Bild>_<Modus>_<QUALITY>[_<TAG>]_job<ID>/
#      run_info.txt            Einstellungen, Befehle, Laufzeiten, Status
#      prompt.txt              verwendeter Prompt; captions.json = Prompt pro Abschnitt
#      negativ_prompt.txt      verwendeter Negativ-Prompt (nur bei full)
#      input_<Bild>            Kopie des Eingabebildes
#      lyra.log                komplette Ausgabe von Lyra
#      zoom: videos/<Bild>.mp4 Gesamtvideo; <Bild>/zoom_in.mp4, zoom_out.mp4 = oben Gedächtnis, unten Ergebnis
#      traj: <Bild>.mp4 Video; <Bild>_gedaechtnis.mp4 = oben Gedächtnis, unten Ergebnis; trajectory/ = Kamerafahrt
#      <Video>_gs_ours/ bzw. _gs_chunked/   3D-Szene (reconstructed_scene.ply)
#      HERKUNFT=1: <Video>_herkunft.mp4/.csv/.png/.npz (Frames) und <Video>_gs_*/herkunft/ (Splats)
#  Zusätzlich eine Zeile pro Lauf in <Workspace>/outputs/runs.tsv (bzw. in der des Experiments).
# =============================================================================
set -eo pipefail

# ---- Knoten prüfen ---------------------------------------------------------------
# Auf einzelnen Capella-Knoten ist das Dateisystem cat manchmal nicht eingehängt. Ein Job bricht
# dort sofort ab – und weil der Knoten dadurch immer frei ist, landet der nächste Job gern wieder
# dort. Deshalb hier prüfen und den Job ohne diesen Knoten neu einreihen (höchstens 3-mal).
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  NODE=${SLURMD_NODENAME:-$(hostname -s)}
  echo "Knoten: $NODE"
  WS_ROOT=${LYRA_DATA_ROOT:-/data}/${LYRA_FS:-cat}/ws
  if ! timeout 60 ls -d "$WS_ROOT" >/dev/null 2>&1; then
    echo "FEHLER: $WS_ROOT ist auf Knoten $NODE nicht erreichbar – ein Problem dieses Knotens, nicht deines Workspaces." >&2
    JOBINFO=$(scontrol show job -o "$SLURM_JOB_ID" 2>/dev/null || true)
    feld() { grep -oE "(^| )$1=[^ ]*" <<< "$JOBINFO" | head -n 1 | sed "s/^ *$1=//" || true; }
    # bisher ausgeschlossene Knoten dieses Jobs (eigenes --exclude oder frühere Versuche) behalten
    PREV=$(feld ExcNodeList)
    [[ $PREV == "(null)" ]] && PREV=""
    EXCL=${PREV:+$PREV,}$NODE
    SELF=${SLURM_SUBMIT_DIR:-$HOME/lyra2}/lyra2_run.sbatch
    TL=$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null || true)
    TLA=()
    [[ -n $TL && $TL != UNLIMITED ]] && TLA=(--time="$TL")
    # Jobname und Slurm-Log behalten: der neue Job schreibt im selben Log weiter
    JN=$(feld JobName)
    SO=$(feld StdOut)
    [[ -n $JN ]] && TLA+=(--job-name="$JN")
    [[ -n $SO && $SO != "(null)" ]] && TLA+=(--output="$SO" --open-mode=append)
    if (( ${LYRA_RETRY:-0} < 3 )) && [[ -f $SELF ]] &&
       NEW=$(cd "$(dirname "$SELF")" && LYRA_RETRY=$(( ${LYRA_RETRY:-0} + 1 )) \
             sbatch --parsable --exclude="$EXCL" "${TLA[@]}" "$SELF"); then
      echo "Automatisch neu eingereiht als Job ${NEW%%;*} (ohne Knoten $EXCL) – siehe squeue --me." >&2
      [[ -n $SO && $SO != "(null)" ]] && echo "Die Ausgabe des neuen Jobs geht in diesem Log weiter." >&2
    else
      echo "Bitte selbst neu abschicken, mit: sbatch --exclude=$EXCL ${TLA[*]} lyra2_run.sbatch" >&2
    fi
    echo "Am besten den Knoten an hpc-support@tu-dresden.de melden (Job $SLURM_JOB_ID, Knoten $NODE, $WS_ROOT fehlt)." >&2
    exit 1
  fi
fi

MODE=${MODE:-zoom}
QUALITY=${QUALITY:-fast}
SEED=${SEED:-1}
TAG=${TAG:-}
CHUNK_PROMPTS=${CHUNK_PROMPTS:-1}
ZOOM_LORA_WEIGHTS=${ZOOM_LORA_WEIGHTS:-0 0}

case $MODE in zoom|traj) ;; *) echo "FEHLER: MODE muss zoom oder traj sein" >&2; exit 1 ;; esac
case $QUALITY in fast|full) ;; *) echo "FEHLER: QUALITY muss fast oder full sein" >&2; exit 1 ;; esac
read -ra ZLW <<< "$ZOOM_LORA_WEIGHTS"
(( ${#ZLW[@]} == 2 )) || { echo "FEHLER: ZOOM_LORA_WEIGHTS braucht zwei Zahlen, z. B. \"0 0\"" >&2; exit 1; }
ZOOM_IN=${ZOOM_IN:-0.5}
ZOOM_IN_FRAMES=${ZOOM_IN_FRAMES:-81}
if [[ $QUALITY == full ]]; then
  ZOOM_OUT=${ZOOM_OUT:-1.5}; ZOOM_OUT_FRAMES=${ZOOM_OUT_FRAMES:-241}
else
  ZOOM_OUT=${ZOOM_OUT:-1.0}; ZOOM_OUT_FRAMES=${ZOOM_OUT_FRAMES:-81}
fi
ZOOM_BODEN=${ZOOM_BODEN:-auto}
if [[ $MODE == zoom ]]; then
  for n in "$ZOOM_IN_FRAMES" "$ZOOM_OUT_FRAMES"; do
    if ! [[ $n =~ ^[0-9]+$ ]] || (( n < 81 || (n - 1) % 80 != 0 )); then
      echo "FEHLER: ZOOM_IN_FRAMES/ZOOM_OUT_FRAMES müssen 81, 161, 241, … sein (1 + 80·k), nicht '$n'" >&2; exit 1
    fi
  done
  for s in "$ZOOM_IN" "$ZOOM_OUT"; do
    [[ $s =~ ^[0-9]*\.?[0-9]+$ ]] || { echo "FEHLER: ZOOM_IN/ZOOM_OUT müssen Zahlen sein, z. B. 0.75, nicht '$s'" >&2; exit 1; }
  done
  if ! [[ $ZOOM_BODEN == auto || $ZOOM_BODEN == aus || $ZOOM_BODEN =~ ^[0-9.]+,[0-9.]+$ ]]; then
    echo "FEHLER: ZOOM_BODEN ist auto, aus oder ein Bildpunkt X,Y (z. B. 445,295), nicht '$ZOOM_BODEN'" >&2; exit 1
  fi
fi
read -ra XA <<< "${EXTRA_ARGS:-}"
read -ra RCA <<< "${RECON_ARGS:-}"
read -ra HKA <<< "${HERKUNFT_ARGS:-}"
EXPERIMENT=${EXPERIMENT:-}
HERKUNFT=${HERKUNFT:-0}
if [[ -n $EXPERIMENT && ! $EXPERIMENT =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "FEHLER: EXPERIMENT darf nur Buchstaben, Ziffern und . _ - enthalten, nicht '$EXPERIMENT'" >&2; exit 1
fi
[[ $HERKUNFT == 0 || $HERKUNFT == 1 ]] || { echo "FEHLER: HERKUNFT ist 0 oder 1" >&2; exit 1; }
RECON_CHUNKS=${RECON_CHUNKS:-auto}
[[ $RECON_CHUNKS == auto || $RECON_CHUNKS =~ ^[1-9][0-9]*$ ]] || { echo "FEHLER: RECON_CHUNKS ist auto oder eine Zahl ≥ 1" >&2; exit 1; }

# Relative Pfade beziehen sich auf den Ordner, aus dem gestartet wurde
START_DIR=$PWD
abspath() { [[ -z $1 || $1 == /* ]] && printf '%s' "$1" || printf '%s/%s' "$START_DIR" "$1"; }
IMAGE_RAW=${IMAGE:-}
PROMPT_RAW=${PROMPT_FILE:-}
IMAGE=$(abspath "$IMAGE_RAW")
PROMPT_FILE=$(abspath "$PROMPT_RAW")
TRAJ=$(abspath "${TRAJ:-}")
AUSGABE=$(abspath "${AUSGABE:-}")
SAMMELN=$(abspath "${SAMMELN:-}")
UEBERSICHT=$(abspath "${UEBERSICHT:-}")
[[ -n ${INPUT_DIR:-} ]] && INPUT_DIR=$(abspath "$INPUT_DIR")
NEG_RAW=${NEG_PROMPT_FILE:-}
case ${NEG_RAW,,} in
  "")              NEG_KIND=standard; NEG_PROMPT_FILE="" ;;
  lyra|aus|leer)   NEG_KIND=lyra;     NEG_PROMPT_FILE="" ;;
  *)               NEG_KIND=datei;    NEG_PROMPT_FILE=$(abspath "$NEG_RAW") ;;
esac

ENV_SCRIPT=${SLURM_SUBMIT_DIR:-$HOME/lyra2}/lyra2_env.sh
[[ -f $ENV_SCRIPT ]] || ENV_SCRIPT=$HOME/lyra2/lyra2_env.sh
SCRIPT_DIR=$(cd "$(dirname "$ENV_SCRIPT")" && pwd)
LAUNCH=$SCRIPT_DIR/lyra2_launch.py
[[ -f $LAUNCH ]] || { echo "FEHLER: $LAUNCH fehlt (gehört neben lyra2_env.sh)" >&2; exit 1; }
if [[ $NEG_KIND == standard && -f $SCRIPT_DIR/negativ_prompt.txt ]]; then
  NEG_PROMPT_FILE=$SCRIPT_DIR/negativ_prompt.txt
fi
if [[ -n $NEG_PROMPT_FILE && ! -f $NEG_PROMPT_FILE ]]; then
  echo "FEHLER: Negativ-Prompt nicht gefunden: $NEG_PROMPT_FILE" >&2; exit 1
fi
load_env() {
  # shellcheck source=lyra2_env.sh
  source "$ENV_SCRIPT"
}
load_env
if [[ $HERKUNFT == 1 && ! -f $SCRIPT_DIR/lyra2_herkunft.py ]]; then
  echo "FEHLER: $SCRIPT_DIR/lyra2_herkunft.py fehlt (für HERKUNFT=1)" >&2; exit 1
fi

# ---- Experiment: eigener Ordner für Eingaben und Ergebnisse ------------------------
OUT_BASE=$LYRA_WS/outputs
if [[ -n $EXPERIMENT ]]; then
  EXP_DIR=$LYRA_WS/experimente/$EXPERIMENT
  OUT_BASE=$EXP_DIR/outputs
  mkdir -p "$EXP_DIR/inputs" "$OUT_BASE"
  # Bild/Prompt ohne Pfad, die es im Startordner nicht gibt: im Eingabeordner des Experiments suchen
  exp_pfad() {
    if [[ -n $1 && $1 != /* && ! -e $2 && -e $EXP_DIR/inputs/$1 ]]; then printf '%s' "$EXP_DIR/inputs/$1"; else printf '%s' "$2"; fi
  }
  IMAGE=$(exp_pfad "$IMAGE_RAW" "$IMAGE")
  PROMPT_FILE=$(exp_pfad "$PROMPT_RAW" "$PROMPT_FILE")
fi

# ---- Bild und Prompt bestimmen -------------------------------------------------
if [[ -z $IMAGE ]]; then
  INPUT_DIR=${INPUT_DIR:-$LYRA_ROOT/assets/samples}
  SAMPLE_ID=${SAMPLE_ID:-4}
  mapfile -t _imgs < <(find "$INPUT_DIR" -maxdepth 1 -type f \( -name '*.png' -o -name '*.jpg' -o -name '*.jpeg' \
                         -o -name '*.PNG' -o -name '*.JPG' -o -name '*.JPEG' \) -printf '%f\n' | LC_ALL=C sort)
  if (( SAMPLE_ID >= ${#_imgs[@]} )); then
    echo "FEHLER: SAMPLE_ID $SAMPLE_ID, aber nur ${#_imgs[@]} Bilder in $INPUT_DIR" >&2; exit 1
  fi
  IMAGE=${INPUT_DIR%/}/${_imgs[$SAMPLE_ID]}
fi
[[ -f $IMAGE ]] || { echo "FEHLER: Bild nicht gefunden: $IMAGE${EXPERIMENT:+ (auch nicht in $EXP_DIR/inputs/)}" >&2; exit 1; }
IMAGE=$(readlink -f "$IMAGE")
STEM=$(basename "${IMAGE%.*}")
PROMPT_FILE=${PROMPT_FILE:-${IMAGE%.*}.txt}
[[ -f $PROMPT_FILE ]] || { echo "FEHLER: Prompt-Datei nicht gefunden: $PROMPT_FILE${EXPERIMENT:+ (auch nicht in $EXP_DIR/inputs/)}" >&2; exit 1; }
PROMPT_FILE=$(readlink -f "$PROMPT_FILE")
case $PROMPT_FILE in
  *.json)
    [[ $MODE == traj ]] || { echo "FEHLER: .json-Prompts (pro Abschnitt) gehen nur mit MODE=traj" >&2; exit 1; }
    PROMPT_KIND=json; PROMPT_TEXT="" ;;
  *)
    PROMPT_KIND=text
    PROMPT_TEXT=$(tr '\n\r\t' '   ' < "$PROMPT_FILE" | tr -s ' ' | sed 's/^ //; s/ $//')
    [[ -n $PROMPT_TEXT ]] || PROMPT_KIND=leer ;;     # leere Datei = Lauf ohne Text
esac
if [[ -n $TRAJ && ! -f $TRAJ ]]; then echo "FEHLER: TRAJ nicht gefunden: $TRAJ" >&2; exit 1; fi

# Art der Fahrt für den Ordnernamen
MODE_LABEL=$MODE
if [[ $MODE == traj ]]; then
  if [[ -n $TRAJ ]]; then MODE_LABEL=traj-datei
  elif [[ " ${TRAJ_ARGS:-} " =~ --pattern[=\ ]+umschau ]]; then MODE_LABEL=traj-umschau
  else MODE_LABEL=traj-folge
  fi
fi

# ---- Ausgabeordner: mit Zeitstempel oder fest vorgegeben (AUSGABE) -----------------
RUN_TS=$(date +%Y-%m-%d_%H%M%S)
JOB=${SLURM_JOB_ID:-local}
SAFE_STEM=${STEM//[^A-Za-z0-9._-]/_}
SAFE_TAG=${TAG//[^A-Za-z0-9._-]/_}
if [[ -n $AUSGABE ]]; then
  if [[ -e $AUSGABE && ! -d $AUSGABE ]] || [[ -d $AUSGABE && -n $(ls -A "$AUSGABE") ]]; then
    echo "FEHLER: Ausgabeordner $AUSGABE gibt es schon (nicht leer) – bitte umbenennen oder einen anderen wählen" >&2
    exit 1
  fi
  OUT=$AUSGABE
else
  OUT=$OUT_BASE/${RUN_TS}_${SAFE_STEM}_${MODE_LABEL}_${QUALITY}${SAFE_TAG:+_$SAFE_TAG}_job${JOB}
fi
mkdir -p "$OUT" "$OUT_BASE"
[[ -n $UEBERSICHT ]] && mkdir -p "$(dirname "$UEBERSICHT")"
LOG=$OUT/lyra.log
INFO=$OUT/run_info.txt
cp "$IMAGE" "$OUT/input_$(basename "$IMAGE")"
if [[ $PROMPT_KIND == json ]]; then
  cp "$PROMPT_FILE" "$OUT/captions.json"
else
  printf '%s\n' "$PROMPT_TEXT" > "$OUT/prompt.txt"
fi
# Text für Lyra. Einen leeren Prompt nimmt Lyra nur über --prompt_dir an (leere <Bild>.txt darin):
# --prompt "" gilt dort als "kein Prompt angegeben" und bricht ab.
if [[ $PROMPT_KIND == leer ]]; then
  mkdir -p "$OUT/prompt_leer"
  : > "$OUT/prompt_leer/$STEM.txt"
  TEXT_ARGS=(--prompt_dir "$OUT/prompt_leer")
else
  TEXT_ARGS=(--prompt "$PROMPT_TEXT")
fi
LAUNCH_ARGS=()
if [[ -n $NEG_PROMPT_FILE && $QUALITY == full ]]; then
  cp "$NEG_PROMPT_FILE" "$OUT/negativ_prompt.txt"
  LAUNCH_ARGS=(--negative-prompt-file "$OUT/negativ_prompt.txt")
fi
[[ $HERKUNFT == 1 ]] && LAUNCH_ARGS+=(--herkunft)

info() {   # Spaltenbreite nach Zeichen (nicht Bytes), damit Umlaute nicht verschieben
  local pad=$(( 19 - ${#1} ))
  (( pad < 1 )) && pad=1
  printf '%s%*s%s\n' "$1" "$pad" '' "$2" >> "$INFO"
}
echo "# Lyra-2.0-Lauf" > "$INFO"
info "Start:" "$(date '+%Y-%m-%d %H:%M:%S')"
info "Job-ID:" "$JOB"
info "Knoten:" "$(hostname)"
info "GPU:" "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
info "Modus:" "$MODE_LABEL"
info "Qualität:" "$QUALITY"
info "Seed:" "$SEED"
info "Tag:" "${TAG:--}"
[[ -n $EXPERIMENT ]] && info "Experiment:" "$EXPERIMENT ($EXP_DIR)"
[[ $HERKUNFT == 1 ]] && info "Herkunft:" "ja (orange = Original, blau = generiert)${HERKUNFT_ARGS:+, Optionen: $HERKUNFT_ARGS}"
info "Bild:" "$IMAGE"
info "Prompt-Datei:" "$PROMPT_FILE"
[[ $PROMPT_KIND == leer ]] && info "Prompt:" "leer – Lyra bekommt keinen Text"
if [[ -z $NEG_PROMPT_FILE ]]; then
  info "Negativ-Prompt:" "Lyra-Standard (leerer Text)"
elif [[ $QUALITY == full ]]; then
  info "Negativ-Prompt:" "$NEG_PROMPT_FILE"
else
  info "Negativ-Prompt:" "keiner (wirkt im fast-Modus nicht)"
fi
[[ $MODE == zoom ]] && info "Zoom-LoRAs:" "realism_boost ${ZLW[0]}, detail_enhancer ${ZLW[1]}"
[[ ${#XA[@]} -gt 0 ]] && info "Extra-Argumente:" "${XA[*]}"
info "Lyra-Commit:" "$(git -C "$LYRA_REPO" log -1 --format='%h (%cs)' 2>/dev/null || echo '?')"
info "NVTE_FUSED_ATTN:" "${NVTE_FUSED_ATTN:-}"

# ---- Abschluss: Status in run_info.txt und runs.tsv ------------------------------
# SAMMELN: Paare aus Quelle und Namensendung; vorhandene Dateien als Hardlink (sonst Kopie) ablegen
sammeln() {
  local name=$SAMMELN/${SAFE_STEM}${SAFE_TAG:+_$SAFE_TAG}
  mkdir -p "$SAMMELN" 2>/dev/null || return 0
  while (( $# >= 2 )); do
    if [[ -n $1 && -f $1 ]]; then
      ln -f "$1" "${name}_$2" 2>/dev/null || cp -f "$1" "${name}_$2" 2>/dev/null || true
    fi
    shift 2
  done
}
T0=$SECONDS
finish() {
  local rc=$? status=FEHLER mins idx video=${VIDEO:-} rekon=${RECON_DIR:-}
  [[ $rc -eq 0 ]] && status=OK
  mins=$(( (SECONDS - T0) / 60 ))
  if [[ -n $SAMMELN ]]; then
    sammeln "$video" video.mp4 \
            "${video:+${video%.mp4}_herkunft.mp4}" herkunft_frames.mp4 \
            "${rekon:+$rekon/herkunft/gs_trajectory_herkunft.mp4}" herkunft_3d.mp4 \
            "${rekon:+$rekon/reconstructed_scene.ply}" szene.ply \
            "${rekon:+$rekon/herkunft/reconstructed_scene_herkunft.ply}" szene_herkunft.ply \
            "$OUT/prompt.txt" prompt.txt "$OUT/captions.json" captions.json
    info "Gesammelt in:" "$SAMMELN (${SAFE_STEM}${SAFE_TAG:+_$SAFE_TAG}_*)"
  fi
  info "Ende:" "$(date '+%Y-%m-%d %H:%M:%S')"
  info "Dauer gesamt:" "${mins} min"
  info "Status:" "$status (Exit-Code $rc)"
  [[ -n $SAMMELN ]] && sammeln "$INFO" run_info.txt
  for idx in "$OUT_BASE/runs.tsv" ${UEBERSICHT:+"$UEBERSICHT"}; do
    # Kopfzeile mit >> statt >: beenden zwei Läufe gleichzeitig, geht so keine Zeile verloren
    [[ -s $idx ]] || printf 'zeitstempel\tjob\tmodus\tqualitaet\tbild\tprompt\ttag\tstatus\tminuten\tordner\n' >> "$idx"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$RUN_TS" "$JOB" "$MODE_LABEL" "$QUALITY" "$(basename "$IMAGE")" \
      "$(basename "$PROMPT_FILE")" "${TAG:--}" "$status" "$mins" "$OUT" >> "$idx"
  done
  [[ $status == OK ]] || echo "Lauf fehlgeschlagen, Details: $LOG" >&2
}
trap finish EXIT
trap 'exit 143' TERM

# Befehl protokollieren (Prompt gekürzt) und Ausgabe zusätzlich in lyra.log schreiben
run() {
  local shown="$*"
  [[ -n $PROMPT_TEXT ]] && shown=${shown//"$PROMPT_TEXT"/<prompt.txt>}
  info "Befehl:" "$shown"
  "$@" 2>&1 | tee -a "$LOG"
}

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "Bild: $IMAGE | Prompt: $PROMPT_FILE | Modus: $MODE_LABEL | Qualität: $QUALITY"
echo "Ausgabe: $OUT"

# ---- Video erzeugen --------------------------------------------------------------
SECONDS_GEN=$SECONDS
if [[ $MODE == zoom ]]; then
  GEN_ARGS=(--num_frames_zoom_in "$ZOOM_IN_FRAMES" --num_frames_zoom_out "$ZOOM_OUT_FRAMES"
            --zoom_in_strength "$ZOOM_IN" --zoom_out_strength "$ZOOM_OUT")
  [[ $QUALITY == fast ]] && GEN_ARGS+=(--use_dmd)
  info "Zoom:" "rein ${ZOOM_IN} × center_depth in ${ZOOM_IN_FRAMES} Frames, raus ${ZOOM_OUT} × center_depth in ${ZOOM_OUT_FRAMES} Frames"
  # Fahrtrichtung: parallel zum Boden statt entlang der (leicht nach oben geneigten) Blickachse
  TP=""
  if [[ $ZOOM_BODEN == auto ]]; then
    run python "$SCRIPT_DIR/make_trajectory.py" --image "$IMAGE" --outdir "$OUT/boden" --sequence rein
    TP=$(python - "$OUT/boden/trajectory_info.json" <<'PY'
import json, sys
f = json.load(open(sys.argv[1], encoding="utf-8")).get("floor", {})
if f.get("method", "aus") != "aus" and f.get("travel_image_point"):
    print("%.0f,%.0f" % tuple(f["travel_image_point"]))
PY
)
    [[ -n $TP ]] || echo "Hinweis: Boden nicht gefunden – Zoom entlang der Blickachse wie bei Lyra" >&2
  elif [[ $ZOOM_BODEN != aus ]]; then
    TP=$ZOOM_BODEN
    # nur zur Kontrolle: geschätzte Tiefe in Richtung dieses Punkts ins Log ("Tiefe in Fahrtrichtung")
    run python "$SCRIPT_DIR/make_trajectory.py" --image "$IMAGE" --outdir "$OUT/boden" --sequence rein \
        --vanishing-point "$TP" ||
      echo "Hinweis: Tiefe in Fahrtrichtung nicht bestimmt (make_trajectory.py) – Fahrt trotzdem auf $TP zu" >&2
  fi
  if [[ -n $TP && $ZOOM_BODEN == auto ]]; then
    LAUNCH_ARGS+=(--travel-point "$TP")
    info "Zoom-Richtung:" "parallel zum Boden, auf Bildpunkt $TP zu"
  elif [[ -n $TP ]]; then
    LAUNCH_ARGS+=(--travel-point "$TP")
    info "Zoom-Richtung:" "auf den vorgegebenen Bildpunkt $TP zu (Fluchtpunkt)"
  else
    info "Zoom-Richtung:" "entlang der Blickachse (wie Lyra)"
  fi
  run python "$LAUNCH" zoom "${LAUNCH_ARGS[@]}" -- \
    --input_image_path "$IMAGE" --experiment lyra2 --checkpoint_dir checkpoints/model \
    "${TEXT_ARGS[@]}" --seed "$SEED" --output_path "$OUT" --lora_weights "${ZLW[@]}" \
    "${GEN_ARGS[@]}" "${XA[@]}"
  VIDEO=$OUT/videos/$STEM.mp4
  NUM_FRAMES=$(( ZOOM_IN_FRAMES + ZOOM_OUT_FRAMES ))     # Länge des Gesamtvideos (für die 3D-Rekonstruktion)
  for f in zoom_in zoom_out; do
    [[ -f $OUT/$STEM/$f.mp4 ]] && info "Gedächtnis $f:" "$OUT/$STEM/$f.mp4"
  done
else
  TRAJ_DIR=$OUT/trajectory
  mkdir -p "$TRAJ_DIR"
  if [[ -n $TRAJ ]]; then
    cp "$TRAJ" "$TRAJ_DIR/trajectory.npz"
    for f in trajectory_info.json trajectory_preview.png captions_template.json; do
      [[ -f $(dirname "$TRAJ")/$f ]] && cp "$(dirname "$TRAJ")/$f" "$TRAJ_DIR/"
    done
    info "Kamerafahrt:" "übernommen aus $TRAJ"
  else
    read -ra TA <<< "${TRAJ_ARGS:-}"
    TRAJ_CAP=()
    [[ $PROMPT_KIND == text ]] && TRAJ_CAP=(--caption-file "$OUT/prompt.txt")
    run python "$SCRIPT_DIR/make_trajectory.py" --image "$IMAGE" --outdir "$TRAJ_DIR" "${TRAJ_CAP[@]}" "${TA[@]}"
    info "Kamerafahrt:" "make_trajectory.py ${TRAJ_ARGS:-(Standardwerte)}"
  fi
  NUM_FRAMES=$(python -c 'import sys, numpy as np; n = len(np.load(sys.argv[1])["w2c"]); print(1 + 80 * ((n - 1) // 80))' \
               "$TRAJ_DIR/trajectory.npz")
  info "Frames:" "$NUM_FRAMES"
  if [[ -f $TRAJ_DIR/trajectory_info.json ]]; then
    info "Fahrt:" "$(python - "$TRAJ_DIR/trajectory_info.json" <<'PY'
import json, sys
i = json.load(open(sys.argv[1], encoding="utf-8"))
p, f = i["params"], i.get("floor", {})
txt = p.get("sequence", p.get("pattern", "?"))
if f.get("method", "aus") != "aus":
    txt += f"; parallel zum Boden ({f['method']}, Bild blickt {f['pitch_up_deg']:+.1f}° nach oben)"
print(txt)
PY
)"
  fi

  if [[ $PROMPT_KIND == json ]]; then
    PROMPT_ARGS=(--captions_path "$OUT/captions.json")
  elif [[ $PROMPT_KIND == text && $CHUNK_PROMPTS == 1 && -f $TRAJ_DIR/trajectory_info.json ]]; then
    python - "$TRAJ_DIR/trajectory_info.json" "$OUT/prompt.txt" "$OUT/captions.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1], encoding="utf-8"))
base = " ".join(open(sys.argv[2], encoding="utf-8").read().split())
caps = {str(c["start"]): (base + " The camera " + ", then ".join(c["motion"]) + ".").strip()
        for c in info["chunks"]}
json.dump(caps, open(sys.argv[3], "w", encoding="utf-8"), indent=2, ensure_ascii=False)
PY
    PROMPT_ARGS=(--captions_path "$OUT/captions.json")
    info "Prompt pro Abschnitt:" "captions.json (Grundprompt + Bewegungssatz)"
  else
    if [[ $PROMPT_KIND == text && $CHUNK_PROMPTS == 1 ]]; then
      echo "Hinweis: keine trajectory_info.json zur Kamerafahrt – ein Prompt für alle Abschnitte" >&2
    fi
    PROMPT_ARGS=("${TEXT_ARGS[@]}")    # bei leerem Prompt auch ohne Bewegungssätze: wirklich kein Text
  fi
  # Nach reinen Drehungen (Schwenk im Stand) kann Lyras Tiefenschätzung ihren Maßstab nicht
  # bestimmen (keine Verschiebung im Fenster) -> Gedächtnis mit falscher Tiefe. Mit diesem Schalter
  # nimmt DA3 zusätzlich den letzten Frame jedes Abschnitts dazu, so ist immer Bewegung im Fenster.
  GEN_ARGS=(--da3_include_ar_chunk_last_frames)
  [[ $QUALITY == fast ]] && GEN_ARGS+=(--use_dmd)
  run python "$LAUNCH" traj "${LAUNCH_ARGS[@]}" -- \
    --input_image_path "$IMAGE" --trajectory_path "$TRAJ_DIR/trajectory.npz" \
    --experiment lyra2 --checkpoint_dir checkpoints/model \
    --num_frames "$NUM_FRAMES" --pose_scale 1.0 --seed "$SEED" --output_path "$OUT" \
    "${PROMPT_ARGS[@]}" "${GEN_ARGS[@]}" "${XA[@]}"
  VIDEO=$OUT/$STEM.mp4
  [[ -f $OUT/${STEM}_gedaechtnis.mp4 ]] && info "Gedächtnis-Video:" "$OUT/${STEM}_gedaechtnis.mp4"
fi
[[ -f $VIDEO ]] || { echo "FEHLER: Video nicht gefunden: $VIDEO" >&2; exit 1; }
info "Video:" "$VIDEO"
if [[ $HERKUNFT == 1 ]]; then
  if [[ -f ${VIDEO%.mp4}_herkunft.mp4 ]]; then
    info "Herkunft Frames:" "${VIDEO%.mp4}_herkunft.mp4 (oben eingefärbt, unten Ergebnis)"
  else
    info "Herkunft Frames:" "FEHLT – siehe lyra.log ([herkunft] bzw. [lyra2_launch])"
    echo "Hinweis: ${VIDEO%.mp4}_herkunft.mp4 wurde nicht erzeugt – siehe $LOG" >&2
  fi
fi
info "Dauer Video:" "$(( (SECONDS - SECONDS_GEN) / 60 )) min"
echo "Video-Generierung: $(( (SECONDS - SECONDS_GEN) / 60 )) min"

# ---- 3D-Rekonstruktion (lange Videos in überlappenden Teilen) ----------------------
SECONDS_REC=$SECONDS
if [[ $RECON_CHUNKS == auto ]]; then
  if (( NUM_FRAMES > 500 )); then RECON_CHUNKS=$(( (NUM_FRAMES + 299) / 300 )); else RECON_CHUNKS=1; fi
fi
if (( RECON_CHUNKS > 1 )); then
  run python -m lyra_2._src.inference.vipe_da3_chunked_gs_recon \
    --input_video_path "$VIDEO" --num_chunks "$RECON_CHUNKS" --chunk_size 128 --chunk_overlap 10 "${RCA[@]}"
  RECON_DIR=${VIDEO%.mp4}_gs_chunked
else
  run python -m lyra_2._src.inference.vipe_da3_gs_recon --input_video_path "$VIDEO" "${RCA[@]}"
  RECON_DIR=${VIDEO%.mp4}_gs_ours
fi
info "3D-Teile:" "$RECON_CHUNKS${RECON_ARGS:+ (Optionen: $RECON_ARGS)}"
info "3D-Szene:" "$RECON_DIR/reconstructed_scene.ply"
info "Dauer 3D:" "$(( (SECONDS - SECONDS_REC) / 60 )) min"
echo "3D-Rekonstruktion: $(( (SECONDS - SECONDS_REC) / 60 )) min"

# ---- Herkunft der Gaussian Splats (orange = Original, blau = generiert) -----------
if [[ $HERKUNFT == 1 ]]; then
  SECONDS_HK=$SECONDS
  if run python "$SCRIPT_DIR/lyra2_herkunft.py" "$RECON_DIR" --video "$VIDEO" "${HKA[@]}"; then
    info "Herkunft Splats:" "$RECON_DIR/herkunft/ (reconstructed_scene_herkunft.ply, Videos, herkunft_splats.json)"
  else
    info "Herkunft Splats:" "FEHLER – siehe lyra.log; nachholen: REKON=$RECON_DIR sbatch lyra2_herkunft.sbatch"
    echo "Hinweis: Herkunft der Splats fehlgeschlagen (Video und 3D-Szene sind fertig) – nachholen mit:" >&2
    echo "  REKON=$RECON_DIR sbatch lyra2_herkunft.sbatch" >&2
  fi
  info "Dauer Herkunft:" "$(( (SECONDS - SECONDS_HK) / 60 )) min"
fi

# ---- Zusammenfassung ---------------------------------------------------------------
echo
echo "Ergebnisordner: $OUT"
find "$OUT" -maxdepth 4 -type f \( -name '*.mp4' -o -name '*.ply' -o -name '*.png' -o -name '*.txt' -o -name '*.json' \
  -o -name '*.csv' \) ! -name '*_stride8.mp4' -printf '  %P\n' | sort
echo
echo "Auf den Laptop holen (dort ausführen):"
if [[ $OUT == /data/cat/* ]]; then
  echo "  scp -r capella:$OUT ."      # cat ist nur über Capella erreichbar
else
  echo "  scp -r dataport:$OUT ."
fi
echo "Dauerhaft sichern (auf dem Login-Knoten ausführen):"
SICHER=/projects/p_anker_lyra/lyra2_ergebnisse${EXPERIMENT:+/experimente/$EXPERIMENT}
echo "  mkdir -p $SICHER && cp -r $OUT $SICHER/"
