#!/bin/bash
# =============================================================================
#  lyra2_serie.sh – Bildserie mit Lyra 2.0: ein eigener Job für jedes Bild und jede Prompt-Variante
#
#  Auf dem Login-Knoten ausführen (nicht mit sbatch), im Ordner ~/lyra2:
#    bash lyra2_serie.sh                       alle Bilder abschicken (neue Serie)
#    bash lyra2_serie.sh status [<Serie>]      Stand aller Läufe (ohne Namen: die neueste Serie)
#    bash lyra2_serie.sh nachholen [<Serie>]   fehlgeschlagene Läufe neu abschicken und Prompt-Dateien,
#                                              die seitdem dazugekommen sind, in dieselbe Serie aufnehmen
#
#  Eingaben in <Workspace>/experimente/<EXPERIMENT>/inputs/:
#    bilder/<ID>.png               Bilder, schon auf 832:480 zugeschnitten (Lyra skaliert nur noch)
#    prompts/<ID>_<Variante>.txt   ein Prompt je Variante, z. B. <ID>_caption.txt und <ID>_stil.txt;
#                                  eine leere Datei = Lauf ohne Text, fehlt die Datei, entfällt die Variante
#    fluchtpunkte.txt (optional)   Fahrtrichtung des Zooms pro Bild, eine Zeile "<ID> X,Y" (Bildpunkt im
#                                  832×480-Bild, z. B. der Fluchtpunkt) oder "<ID> auto|aus"; ersetzt ZOOM_BODEN
#
#  Ergebnis in <Workspace>/experimente/<EXPERIMENT>/outputs/<Serie>/:
#    <ID>/<Variante>/      Ergebnisordner des Laufs (wie sonst: run_info.txt, videos/, 3D-Szene, Herkunft)
#    zusammenfassung/      die wichtigsten Dateien aller Läufe in einem Ordner, als Hardlinks (kein
#                          zusätzlicher Platz): <ID>_<Variante>_video.mp4, _herkunft_frames.mp4,
#                          _herkunft_3d.mp4, _szene.ply, _szene_herkunft.ply, _prompt.txt, _run_info.txt
#    uebersicht.tsv        eine Zeile pro beendetem Lauf (Status, Minuten, Ordner)
#    einstellungen.env     Einstellungen und Eingabeordner der Serie (nachholen nimmt dieselben)
#    jobs.tsv, logs/       abgeschickte Jobs und ihre Slurm-Logs
#
#  Einstellungen als Variablen davor (NAME=wert bash lyra2_serie.sh). Standard ist der schnelle
#  Zoom-Lauf rein und raus mit Herkunft:
#    MODE=zoom QUALITY=fast ZOOM_IN=1.5 ZOOM_IN_FRAMES=241 ZOOM_OUT=0.15 ZOOM_OUT_FRAMES=81
#    ZOOM_BODEN=auto ZOOM_LORA_WEIGHTS="0 0" SEED=1 HERKUNFT=1
#    (weitere Variablen von lyra2_run.sbatch wie EXTRA_ARGS oder HERKUNFT_ARGS gehen ebenso durch)
#    EXPERIMENT   Standard sammlung
#    SERIE        Name des Serienordners (Standard: Datum und Uhrzeit, z. B. 2026-10-28_1530)
#    VARIANTEN    Standard "caption stil"
#    NUR          nur diese Bilder, z. B. NUR="irn6150 M010980"
#    ZEIT         Zeitlimit pro Job (Standard: fast 00:45:00, full 01:30:00)
#    EXCLUDE      Knoten auslassen (Standard c122,c124,c134 – dort fehlt /data/cat)
#    TROCKEN=1    nur anzeigen, was abgeschickt würde
# =============================================================================
set -eo pipefail

fehler() { echo "FEHLER: $*" >&2; exit 1; }

AKTION=${1:-start}
NAME_ARG=${2:-}
case $AKTION in
  start|status|nachholen) ;;
  -h|--help|hilfe) sed -n '3,/^# =====/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
  *) fehler "unbekannte Aktion '$AKTION' – start, status oder nachholen (Hilfe: bash $0 hilfe)" ;;
esac

SKRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ -f $SKRIPT_DIR/lyra2_run.sbatch ]] || fehler "$SKRIPT_DIR/lyra2_run.sbatch fehlt (gehört neben dieses Skript)"

# ---- Workspace und Experiment ------------------------------------------------------
LYRA_FS=${LYRA_FS:-cat}
WS_NAME=${LYRA_WS_NAME:-lyra2}
WS=${LYRA_WS:-}
[[ -n $WS && -d $WS ]] || WS=$(ws_find -F "$LYRA_FS" "$WS_NAME" 2>/dev/null || true)
if [[ -z $WS || ! -d $WS ]]; then
  WS=${LYRA_DATA_ROOT:-/data}/$LYRA_FS/ws/$USER-$WS_NAME
  [[ -d $WS ]] || fehler "Workspace '$WS_NAME' auf $LYRA_FS nicht gefunden (ws_list -F $LYRA_FS)"
fi
EXPERIMENT=${EXPERIMENT:-sammlung}
[[ $EXPERIMENT =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fehler "EXPERIMENT darf nur Buchstaben, Ziffern und . _ - enthalten"
SERIEN=$WS/experimente/$EXPERIMENT/outputs

# Einstellungen, die an lyra2_run.sbatch gehen (und in einstellungen.env landen)
LAUF_VARS=(MODE QUALITY SEED ZOOM_IN ZOOM_IN_FRAMES ZOOM_OUT ZOOM_OUT_FRAMES ZOOM_BODEN ZOOM_LORA_WEIGHTS
           HERKUNFT HERKUNFT_ARGS EXTRA_ARGS RECON_ARGS RECON_CHUNKS NEG_PROMPT_FILE TRAJ_ARGS CHUNK_PROMPTS)
TROCKEN=${TROCKEN:-0}
EXCLUDE=${EXCLUDE-c122,c124,c134}
FEHLGESCHLAGEN=0
declare -A JOB_VON=() BILD_VON=() PROMPT_VON=() SQ=() RICHTUNG=()
REIHENFOLGE=()

einstellungen_pruefen() {
  case $MODE in zoom|traj) ;; *) fehler "MODE muss zoom oder traj sein" ;; esac
  case $QUALITY in fast|full) ;; *) fehler "QUALITY muss fast oder full sein" ;; esac
  [[ $HERKUNFT == 0 || $HERKUNFT == 1 ]] || fehler "HERKUNFT ist 0 oder 1"
  if [[ -z ${ZEIT:-} ]]; then
    if [[ $QUALITY == full ]]; then ZEIT=01:30:00; else ZEIT=00:45:00; fi
  fi
  [[ $ZEIT =~ ^([0-9]+-)?[0-9]{1,2}(:[0-9]{2}){1,2}$ ]] || fehler "ZEIT im Slurm-Format, z. B. 00:45:00, nicht '$ZEIT'"
  if [[ $TROCKEN != 1 ]]; then
    command -v sbatch >/dev/null || fehler "sbatch nicht gefunden – bitte auf dem Login-Knoten von Capella ausführen"
  fi
}

einstellungen_text() {
  local t="$MODE, $QUALITY"
  [[ $MODE == zoom ]] && t+=", rein ${ZOOM_IN} × center_depth in ${ZOOM_IN_FRAMES} Frames, raus ${ZOOM_OUT} in ${ZOOM_OUT_FRAMES} Frames, Boden ${ZOOM_BODEN}, LoRAs ${ZOOM_LORA_WEIGHTS}"
  [[ $HERKUNFT == 1 ]] && t+=", Herkunft an"
  printf '%s, Seed %s' "$t" "$SEED"
}

# Warnung, wenn ein Bild nicht etwa 832:480 hat – Lyra würde es verzerren
seitenverhaeltnis_pruefen() {
  command -v file >/dev/null || return 0
  local wh w h
  wh=$(file -b "$1" | grep -oE '[0-9]+ ?x ?[0-9]+' | tail -n 1 | tr -d ' ' || true)
  [[ $wh =~ ^([0-9]+)x([0-9]+)$ ]] || return 0
  w=${BASH_REMATCH[1]}
  h=${BASH_REMATCH[2]}
  if awk -v w="$w" -v h="$h" 'BEGIN { r = (w / h) / (832 / 480); exit !(r < 0.98 || r > 1.02) }'; then
    echo "  Hinweis: $(basename "$1") hat ${w}×${h} Pixel – Lyra streckt es auf 832×480"
  fi
}

# fluchtpunkte.txt lesen: pro Bild "<ID> X,Y" (oder auto/aus) -> RICHTUNG[ID]
fluchtpunkte_laden() {
  local datei=$INPUTS/fluchtpunkte.txt id wert rest zeile
  RICHTUNG=()
  [[ -f $datei ]] || return 0
  while IFS= read -r zeile || [[ -n $zeile ]]; do
    zeile=${zeile%%#*}
    read -r id wert rest <<< "$zeile"
    [[ -n $id ]] || continue
    if [[ -z $wert || -n $rest ]] || ! [[ $wert == auto || $wert == aus || $wert =~ ^[0-9]+(\.[0-9]+)?,[0-9]+(\.[0-9]+)?$ ]]; then
      fehler "fluchtpunkte.txt: Zeile '$zeile' – erwartet wird '<ID> X,Y' (oder '<ID> auto' / '<ID> aus')"
    fi
    RICHTUNG[$id]=$wert
  done < "$datei"
  return 0
}

# Einen Lauf abschicken: $1 ID, $2 Variante, $3 Bild, $4 Prompt-Datei
abschicken() {
  local id=$1 var=$2 antwort job richtung=${RICHTUNG[$1]:-$ZOOM_BODEN}
  local sb=(--parsable --job-name="l2-$id-$var" --output="$S/logs/${id}_${var}_%j.log" --time="$ZEIT")
  [[ -n $EXCLUDE ]] && sb+=(--exclude="$EXCLUDE")
  if [[ $TROCKEN == 1 ]]; then
    printf '  %-12s %-8s -> %s/  Bild %s  Prompt %s  Richtung %s  (%s)\n' "$id" "$var" "$id/$var" "$(basename "$3")" \
      "$(basename "$4")" "$richtung" "${sb[*]:1}"
    return 0
  fi
  if antwort=$(cd "$SKRIPT_DIR" && AUSGABE=$S/$id/$var SAMMELN=$S/zusammenfassung UEBERSICHT=$S/uebersicht.tsv \
                 TAG=$var IMAGE=$3 PROMPT_FILE=$4 EXPERIMENT=$EXPERIMENT ZOOM_BODEN=$richtung \
                 sbatch "${sb[@]}" lyra2_run.sbatch); then
    job=${antwort%%;*}
    printf '  %-12s %-8s Job %s\n' "$id" "$var" "$job"
  else
    job=-
    FEHLGESCHLAGEN=$(( FEHLGESCHLAGEN + 1 ))
    printf '  %-12s %-8s FEHLER beim Abschicken\n' "$id" "$var"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$var" "$job" "$(date '+%Y-%m-%d %H:%M:%S')" "$3" "$4" >> "$S/jobs.tsv"
}

# Läufe aus den Eingaben zusammenstellen (INPUTS, VARIANTEN, NUR) -> PLAN mit Zeilen
# "ID<Tab>Variante<Tab>Bild<Tab>Prompt", HINWEISE, ANZAHL_BILDER
plan_erstellen() {
  local bild id v p bilder=() vars=() nur=() vorhanden
  declare -A gesehen=() gewuenscht=()
  PLAN=()
  HINWEISE=()
  read -ra vars <<< "$VARIANTEN"
  (( ${#vars[@]} > 0 )) || fehler "VARIANTEN ist leer"
  for v in "${vars[@]}"; do
    [[ $v =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fehler "Variante '$v': nur Buchstaben, Ziffern und . _ -"
  done
  read -ra nur <<< "${NUR//,/ }"
  for id in "${nur[@]}"; do gewuenscht[$id]=1; done
  mapfile -t bilder < <(find "$INPUTS/bilder" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) |
                        LC_ALL=C sort)
  ANZAHL_BILDER=${#bilder[@]}
  for bild in "${bilder[@]}"; do
    id=$(basename "${bild%.*}")
    [[ -n ${gesehen[$id]+x} ]] && fehler "Bild $id gibt es doppelt in $INPUTS/bilder/ (verschiedene Endungen)"
    gesehen[$id]=1
    (( ${#nur[@]} == 0 )) || [[ -n ${gewuenscht[$id]+x} ]] || continue
    [[ $id =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fehler "Bildname '$id': nur Buchstaben, Ziffern und . _ - (wird Ordnername)"
    vorhanden=0
    for v in "${vars[@]}"; do
      p=$INPUTS/prompts/${id}_$v.txt
      if [[ ! -f $p ]]; then
        HINWEISE+=("  $id: kein Prompt prompts/${id}_$v.txt – ohne Variante $v")
      else
        grep -q '[^[:space:]]' "$p" || HINWEISE+=("  $id: prompts/${id}_$v.txt ist leer – Variante $v läuft ohne Text")
        PLAN+=("$id"$'\t'"$v"$'\t'"$bild"$'\t'"$p")
        vorhanden=$(( vorhanden + 1 ))
      fi
    done
    (( vorhanden > 0 )) || HINWEISE+=("  $id: keine einzige Prompt-Datei – Bild wird übersprungen")
  done
  for id in "${nur[@]}"; do
    [[ -n ${gesehen[$id]+x} ]] || fehler "NUR: Bild $id nicht in $INPUTS/bilder/"
  done
  return 0
}

# ---- Serie wählen (status, nachholen) ------------------------------------------------
serie_waehlen() {
  local name=${NAME_ARG:-${SERIE:-}}
  if [[ -z $name ]]; then
    S=$(find "$SERIEN" -mindepth 2 -maxdepth 2 -name jobs.tsv -printf '%T@ %h\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2- || true)
    [[ -n $S ]] || fehler "keine Serie in $SERIEN gefunden"
  elif [[ $name == /* ]]; then
    S=${name%/}
  else
    S=$SERIEN/${name%/}
  fi
  [[ -f $S/jobs.tsv ]] || fehler "$S ist keine Serie (jobs.tsv fehlt)"
}

# jobs.tsv lesen; bei mehreren Zeilen pro Lauf (nachgeholt) zählt die letzte
jobs_lesen() {
  local id var job bild prompt
  while IFS=$'\t' read -r id var job _ bild prompt; do
    [[ -z $id || $id == bild ]] && continue
    [[ -n ${JOB_VON[$id/$var]+x} ]] || REIHENFOLGE+=("$id/$var")
    JOB_VON[$id/$var]=$job
    BILD_VON[$id/$var]=$bild
    PROMPT_VON[$id/$var]=$prompt
  done < "$S/jobs.tsv"
}

# Zustand aller eigenen Jobs auf einmal holen; Fehlschlag (Slurm nicht erreichbar) -> Rückgabe 1
squeue_laden() {
  local j z r ausgabe
  ausgabe=$(squeue --me -h -o '%i %T %R' 2>/dev/null) || return 1
  while read -r j z r; do
    [[ -n $j ]] && SQ[$j]="$z $r"
  done <<< "$ausgabe"
  return 0
}

# Musste der Job auf einen anderen Knoten ausweichen (lyra2_run.sbatch: "neu eingereiht als Job N"),
# hat er eine neue Job-ID – der Spur in den Slurm-Logs folgen
aktueller_job() {
  local id=$1 var=$2 j=$3 n _
  for _ in 1 2 3 4 5; do
    [[ -f $S/logs/${id}_${var}_${j}.log ]] || break
    n=$(grep -o 'neu eingereiht als Job [0-9]*' "$S/logs/${id}_${var}_${j}.log" | tail -n 1 | grep -o '[0-9]*$' || true)
    [[ -n $n && $n != "$j" ]] || break
    j=$n
  done
  printf '%s' "$j"
}

# Anteil der Gaussian Splats, die aus dem Originalbild stammen (aus herkunft_splats.json)
splat_anteil() {
  local f a
  for f in "$1"/videos/*_gs_*/herkunft/herkunft_splats.json "$1"/*_gs_*/herkunft/herkunft_splats.json; do
    [[ -f $f ]] || continue
    a=$(grep -o '"anteil_original": *[0-9.]*' "$f" | head -n 1 | grep -o '[0-9.]*$' || true)
    if [[ -n $a ]]; then
      awk -v a="$a" 'BEGIN { printf "%.0f %%", 100 * a }'
      return 0
    fi
  done
}

# Zustand eines Laufs: $1 ID, $2 Variante, $3 Job aus jobs.tsv -> Z_ART, Z_TEXT, Z_JOB, Z_MIN, Z_ANTEIL
zustand() {
  local d=$S/$1/$2 st=""
  Z_JOB=$3 Z_MIN="" Z_ANTEIL="" Z_TEXT=""
  [[ $Z_JOB == - ]] || Z_JOB=$(aktueller_job "$1" "$2" "$3")
  if [[ -f $d/run_info.txt ]]; then
    st=$(sed -n 's/^Status: *//p' "$d/run_info.txt" | tail -n 1)
    Z_MIN=$(sed -n 's/^Dauer gesamt: *//p' "$d/run_info.txt" | tail -n 1)
  fi
  if [[ $st == OK* ]]; then
    Z_ART=ok Z_TEXT=OK
    Z_ANTEIL=$(splat_anteil "$d")
  elif [[ -n $st ]]; then
    Z_ART=fehler Z_TEXT="FEHLER ${st#FEHLER }, siehe $1/$2/lyra.log"
  elif [[ $Z_JOB != - && -n ${SQ[$Z_JOB]:-} ]]; then
    case ${SQ[$Z_JOB]} in
      RUNNING*) Z_ART=laeuft Z_TEXT="läuft auf ${SQ[$Z_JOB]#RUNNING }" ;;
      PENDING*) Z_ART=wartet Z_TEXT="wartet ${SQ[$Z_JOB]#PENDING }" ;;
      *)        Z_ART=laeuft Z_TEXT=${SQ[$Z_JOB]} ;;
    esac
  elif [[ -d $d ]]; then
    Z_ART=abgebrochen Z_TEXT="abgebrochen (kein Status in run_info.txt), siehe logs/"
  elif [[ $Z_JOB == - ]]; then
    Z_ART=fehlt Z_TEXT="nicht abgeschickt"
  else
    Z_ART=fehlt Z_TEXT="nicht gelaufen, siehe logs/${1}_${2}_${3}.log"
  fi
}

# =============================================================================
#  status
# =============================================================================
if [[ $AKTION == status ]]; then
  serie_waehlen
  jobs_lesen
  squeue_laden || echo "Hinweis: squeue antwortet nicht – laufende Jobs werden nicht erkannt" >&2
  echo "Serie: $S"
  if [[ -f $S/einstellungen.env ]]; then
    grep -m 1 '^# ' "$S/einstellungen.env" | sed 's/^# /  /' || true
  fi
  echo
  printf '%-12s %-9s %-9s %-8s %-9s %s\n' Bild Variante Job Dauer Original Zustand
  declare -A ANZAHL=()
  for key in "${REIHENFOLGE[@]}"; do
    zustand "${key%%/*}" "${key#*/}" "${JOB_VON[$key]}"
    ANZAHL[$Z_ART]=$(( ${ANZAHL[$Z_ART]:-0} + 1 ))
    printf '%-12s %-9s %-9s %-8s %-9s %s\n' "${key%%/*}" "${key#*/}" "$Z_JOB" "${Z_MIN:--}" "${Z_ANTEIL:--}" "$Z_TEXT"
  done
  echo
  echo "Original = Anteil der Gaussian Splats, die aus dem Originalbild stammen (orange)"
  printf 'OK %s · läuft %s · wartet %s · Fehler %s\n' "${ANZAHL[ok]:-0}" "${ANZAHL[laeuft]:-0}" "${ANZAHL[wartet]:-0}" \
    "$(( ${ANZAHL[fehler]:-0} + ${ANZAHL[abgebrochen]:-0} + ${ANZAHL[fehlt]:-0} ))"
  if (( ${ANZAHL[fehler]:-0} + ${ANZAHL[abgebrochen]:-0} + ${ANZAHL[fehlt]:-0} > 0 )); then
    echo "Fehlgeschlagene neu abschicken:  bash $0 nachholen $(basename "$S")"
  fi
  if (( ${ANZAHL[laeuft]:-0} + ${ANZAHL[wartet]:-0} == 0 )); then
    echo
    echo "Ergebnisse auf den PC holen (dort ausführen):"
    echo "  scp -r capella:$S/zusammenfassung ."
    echo "Dauerhaft sichern (Workspaces auf cat laufen ab):"
    SICHER=/projects/p_anker_lyra/lyra2_ergebnisse/experimente/$EXPERIMENT
    echo "  mkdir -p $SICHER && cp -a $S $SICHER/"   # -a behält die Hardlinks: kein doppelter Platz
  fi
  exit 0
fi

# =============================================================================
#  nachholen
# =============================================================================
if [[ $AKTION == nachholen ]]; then
  serie_waehlen
  if [[ -f $S/einstellungen.env ]]; then
    # shellcheck source=/dev/null
    source "$S/einstellungen.env"   # dieselben Einstellungen wie beim ersten Abschicken
  fi
  einstellungen_pruefen
  export "${LAUF_VARS[@]}"
  jobs_lesen
  squeue_laden || fehler "squeue antwortet nicht – ohne den Stand der Jobs wird nichts neu abgeschickt"
  INPUTS=${INPUTS:-${SERIE_INPUTS:-$WS/experimente/$EXPERIMENT/inputs}}
  VARIANTEN=${VARIANTEN:-${SERIE_VARIANTEN:-caption stil}}
  NUR=${NUR-${SERIE_NUR:-}}
  fluchtpunkte_laden
  echo "Serie: $S"
  echo "Einstellungen: $(einstellungen_text); Zeitlimit $ZEIT"
  n=0
  verschoben=0
  for key in "${REIHENFOLGE[@]}"; do
    id=${key%%/*} var=${key#*/}
    zustand "$id" "$var" "${JOB_VON[$key]}"
    case $Z_ART in ok|laeuft|wartet) continue ;; esac
    if [[ ! -f ${BILD_VON[$key]} || ! -f ${PROMPT_VON[$key]} ]]; then
      echo "  $id $var: Bild oder Prompt fehlt (${BILD_VON[$key]}, ${PROMPT_VON[$key]}) – übersprungen"
      continue
    fi
    echo "  $id $var: $Z_TEXT"
    if [[ $TROCKEN != 1 ]]; then
      # alten Versuch aufheben, aber aus dem Weg räumen
      if [[ -d $S/$key ]]; then
        mkdir -p "$S/fehlversuche"
        mv "$S/$key" "$S/fehlversuche/${id}_${var}_job${Z_JOB}"
        verschoben=$(( verschoben + 1 ))
      fi
      rm -f "$S/zusammenfassung/${id}_${var}_"*
    fi
    abschicken "$id" "$var" "${BILD_VON[$key]}" "${PROMPT_VON[$key]}"
    n=$(( n + 1 ))
  done
  # Prompt-Dateien, die seit dem Abschicken dazugekommen sind (etwa eine weitere Variante), mit aufnehmen
  neu=0
  if [[ -d $INPUTS/bilder && -d $INPUTS/prompts ]]; then
    plan_erstellen
    for zeile in "${PLAN[@]}"; do
      IFS=$'\t' read -r id var bild p <<< "$zeile"
      [[ -z ${JOB_VON[$id/$var]+x} ]] || continue
      if [[ -e $S/$id/$var ]]; then
        echo "  $id $var: Ordner $id/$var gibt es schon, aber nicht in jobs.tsv – übersprungen"
        continue
      fi
      leer=""
      grep -q '[^[:space:]]' "$p" || leer=" (leerer Prompt)"
      echo "  $id $var: neu dazugekommen$leer"
      [[ $TROCKEN == 1 ]] || mkdir -p "$S/$id"
      abschicken "$id" "$var" "$bild" "$p"
      n=$(( n + 1 ))
      neu=$(( neu + 1 ))
    done
  else
    echo "Hinweis: Eingabeordner $INPUTS nicht gefunden – nur fehlgeschlagene Läufe werden nachgeholt" >&2
  fi
  if (( n == 0 )); then
    echo "Nichts nachzuholen – alle Läufe sind fertig oder in der Warteschlange, und es gibt keine neuen Prompts."
  elif [[ $TROCKEN == 1 ]]; then
    echo "Nur angezeigt (TROCKEN=1) – nichts abgeschickt."
  else
    zusatz=""
    (( neu == 0 )) || zusatz=" (davon $neu neu dazugekommen)"
    echo "$(( n - FEHLGESCHLAGEN )) von $n Läufen abgeschickt$zusatz."
    (( verschoben == 0 )) || echo "Die alten Versuche liegen in $S/fehlversuche/"
    echo "Stand:  bash $0 status $(basename "$S")"
  fi
  exit 0
fi

# =============================================================================
#  start: neue Serie
# =============================================================================
MODE=${MODE:-zoom}
QUALITY=${QUALITY:-fast}
SEED=${SEED:-1}
ZOOM_IN=${ZOOM_IN:-1.5}
ZOOM_IN_FRAMES=${ZOOM_IN_FRAMES:-241}
ZOOM_OUT=${ZOOM_OUT:-0.15}
ZOOM_OUT_FRAMES=${ZOOM_OUT_FRAMES:-81}
ZOOM_BODEN=${ZOOM_BODEN:-auto}
ZOOM_LORA_WEIGHTS=${ZOOM_LORA_WEIGHTS:-0 0}
HERKUNFT=${HERKUNFT:-1}
einstellungen_pruefen
export "${LAUF_VARS[@]}"

INPUTS=${INPUTS:-$WS/experimente/$EXPERIMENT/inputs}
VARIANTEN=${VARIANTEN:-caption stil}
NUR=${NUR:-}
[[ -d $INPUTS/bilder ]] || fehler "$INPUTS/bilder/ fehlt – dort gehören die Bilder hin (<ID>.png)"
[[ -d $INPUTS/prompts ]] || fehler "$INPUTS/prompts/ fehlt – dort gehören die Prompts hin (<ID>_<Variante>.txt)"
SERIE=${SERIE:-$(date +%Y-%m-%d_%H%M)}
[[ $SERIE =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fehler "SERIE darf nur Buchstaben, Ziffern und . _ - enthalten"
S=$SERIEN/$SERIE
[[ -e $S ]] && fehler "Serie $S gibt es schon – anderen Namen wählen (SERIE=…) oder: bash $0 nachholen $SERIE"

# Bilder, Prompts und Fahrtrichtungen zusammensuchen
plan_erstellen
fluchtpunkte_laden
(( ANZAHL_BILDER > 0 )) || fehler "keine Bilder (.png/.jpg) in $INPUTS/bilder/"
(( ${#PLAN[@]} > 0 )) || fehler "nichts abzuschicken (keine passenden Prompts in $INPUTS/prompts/)"

if (( ${#PLAN[@]} == 1 )); then wort="1 Lauf"; else wort="${#PLAN[@]} Läufe, jeder"; fi
echo "Serie $SERIE (Experiment $EXPERIMENT): $wort als eigener Job"
echo "  Einstellungen: $(einstellungen_text)"
echo "  Zeitlimit pro Job $ZEIT${EXCLUDE:+, ohne Knoten $EXCLUDE}"
for v in EXTRA_ARGS HERKUNFT_ARGS RECON_ARGS RECON_CHUNKS NEG_PROMPT_FILE TRAJ_ARGS; do
  [[ -n ${!v:-} ]] && echo "  zusätzlich: $v=${!v}"
done
for h in "${HINWEISE[@]}"; do echo "$h"; done
if (( ${#RICHTUNG[@]} > 0 )); then
  echo "  Fahrtrichtung aus fluchtpunkte.txt für ${#RICHTUNG[@]} Bilder, sonst ZOOM_BODEN=$ZOOM_BODEN"
  declare -A IM_PLAN=()
  for zeile in "${PLAN[@]}"; do IM_PLAN[${zeile%%$'\t'*}]=1; done
  for id in "${!RICHTUNG[@]}"; do
    [[ -n ${IM_PLAN[$id]+x} ]] || echo "  Hinweis: fluchtpunkte.txt nennt $id, das Bild ist aber nicht dabei"
  done
fi
declare -A GEPRUEFT=()
for zeile in "${PLAN[@]}"; do
  IFS=$'\t' read -r id v bild p <<< "$zeile"
  [[ -n ${GEPRUEFT[$id]+x} ]] && continue
  GEPRUEFT[$id]=1
  seitenverhaeltnis_pruefen "$bild"
done
echo "  Ziel: $S"
echo

if [[ $TROCKEN != 1 ]]; then
  mkdir -p "$S/logs" "$S/zusammenfassung"
  {
    echo "# Serie $SERIE, abgeschickt $(date '+%Y-%m-%d %H:%M') – $(einstellungen_text)"
    printf 'EXPERIMENT=%q\nSERIE_INPUTS=%q\nSERIE_VARIANTEN=%q\nSERIE_NUR=%q\n' "$EXPERIMENT" "$INPUTS" "$VARIANTEN" "$NUR"
    for v in "${LAUF_VARS[@]}"; do printf '%s=%q\n' "$v" "${!v:-}"; done
  } > "$S/einstellungen.env"
  printf 'bild\tvariante\tjob\tabgeschickt\tbilddatei\tpromptdatei\n' > "$S/jobs.tsv"
fi
for zeile in "${PLAN[@]}"; do
  IFS=$'\t' read -r id v bild p <<< "$zeile"
  [[ $TROCKEN == 1 ]] || mkdir -p "$S/$id"
  abschicken "$id" "$v" "$bild" "$p"
done
echo
if [[ $TROCKEN == 1 ]]; then
  echo "Nur angezeigt (TROCKEN=1) – nichts abgeschickt."
  exit 0
fi
echo "$(( ${#PLAN[@]} - FEHLGESCHLAGEN )) von ${#PLAN[@]} Jobs abgeschickt. Serie: $S"
(( FEHLGESCHLAGEN == 0 )) || echo "Nicht abgeschickte Läufe später nachholen:  bash $0 nachholen $SERIE"
echo "Stand ansehen:  bash $0 status        (oder squeue --me)"
echo "Ergebnisse auf den PC holen, wenn alles fertig ist (dort ausführen):"
echo "  scp -r capella:$S/zusammenfassung ."
