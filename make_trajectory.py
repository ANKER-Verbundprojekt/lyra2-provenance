#!/usr/bin/env python
"""
make_trajectory.py – eigene Kamerafahrten für Lyra 2.0 (lyra2_custom_traj_inference.py)

Die Fahrt wird als Folge von Bausteinen beschrieben (--sequence):

  rein      ein Schritt vorwärts (--step × center_depth in --move-frames Frames)
  zurueck   ein Schritt rückwärts
  raus      zurück zum Startpunkt (so viele Abschnitte, wie die Strecke braucht)
  schwenk   --turn-deg nach links, zurück zur Mitte, nach rechts, zurück zur Mitte
  links     nach links und zurück zur Mitte
  rechts    nach rechts und zurück zur Mitte

  Gleiche Fahrbausteine hintereinander ("rein rein") werden zu einer durchgehenden
  Fahrt ohne Zwischenstopp zusammengezogen.

  Standard: "rein rein schwenk rein raus"
    = 160 + 4·80 + 80 + 240 + 1 = 801 Frames = 10 Lyra-Abschnitte = 50 s bei 16 fps

  --pattern umschau erzeugt die alte Fahrt vom 21.10. (90°-Drehungen an Stationen).

Fahrt parallel zum Boden (--floor auto, Standard):
  Die Kamera fährt parallel zum Boden statt entlang ihrer Blickachse und dreht sich um
  die Senkrechte des Raums. Die Bodenebene wird aus der Tiefenkarte des Startbildes
  geschätzt (unterer Bildteil, RANSAC – wie Lyras --ground_plane_align im Zoom-Modus).
  Ohne das steigt die Kamera Richtung Decke, wenn das Bild leicht nach oben blickt
  (Fluchtpunkt unter der Bildmitte). --vanishing-point X,Y gibt die Fahrtrichtung
  stattdessen als Bildpunkt vor (Pixel im 832×480-Bild).

Strecken werden wie im Zoom-Modus von Lyra relativ zur Szenentiefe gemessen:
  center_depth = 25-%-Quantil der Tiefe des Startbildes (wie lyra2_zoomgs_inference.py).
Die Tiefe wird mit denselben Lyra-Funktionen geschätzt wie später in der Generierung
(DA3 + Skalierung auf MoGe), dafür braucht dieser Schritt eine GPU.

Aufruf (im Lyra-Environment, im Ordner Lyra-2):
  python ~/lyra2/make_trajectory.py --image BILD.png --outdir ORDNER [Optionen]
  Nur Vorschau ohne GPU (center_depth = 1, Brennweite aus --fov, keine Bodenschätzung):
  python ~/lyra2/make_trajectory.py --image BILD.png --outdir ORDNER --no-depth

Ausgabe in ORDNER:
  trajectory.npz           w2c (N,4,4), intrinsics (N,3,3), image_height, image_width
  trajectory_info.json     alle Parameter, Tiefenwerte, Boden, Abschnitte, Drehgeschwindigkeiten
  trajectory_preview.png   Draufsicht und Blickwinkel über die Zeit
  captions_template.json   Prompt pro Lyra-Abschnitt (Grundprompt + Bewegungssatz)

Konvention (wie Lyras Beispiele): OpenCV-Kamera (x rechts, y unten, z Blickrichtung),
w2c = Welt -> Kamera, Welt = Startkamera, Frame 0 = Einheitsmatrix.
Positiver Gierwinkel = Blick nach links.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys

import numpy as np

CHUNK = 80          # Lyra erzeugt Abschnitte zu 80 Frames; Gesamtlänge = 1 + 80*k
DEFAULT_DA3 = "depth-anything/DA3NESTED-GIANT-LARGE-1.1"   # wie lyra2_custom_traj_inference.py
DEFAULT_SEQUENCE = "rein rein schwenk rein raus"
TOKENS = ("rein", "zurueck", "raus", "schwenk", "links", "rechts")
PATTERNS = ("folge", "umschau")
DEFAULTS = {        # musterabhängige Standardwerte
    "folge": {"turn_deg": 45.0, "turn_frames": 80},
    "umschau": {"turn_deg": 90.0, "turn_frames": 60},
}
# Zum Vergleich: Lyras Beispielfahrten (assets/custom_trajectory_examples) drehen im
# Mittel 0,25°/Frame, höchstens 1,25°/Frame und höchstens ~22° pro 80-Frame-Abschnitt.
EXAMPLE_MAX_DEG_PER_FRAME = 1.25
UP0 = np.array([0.0, -1.0, 0.0])   # Bild-oben in Kamerakoordinaten (OpenCV: y zeigt nach unten)


# --------------------------------------------------------------------------- Geometrie
def rot_axis(axis, deg: float) -> np.ndarray:
    """Drehung um eine Achse (Rechte-Hand-Regel). Um die Raum-Senkrechte (zeigt nach
    oben) bedeutet +deg einen Blick nach links."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    a = math.radians(deg)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * kx + (1.0 - math.cos(a)) * (kx @ kx)


class Frame:
    """Raumachsen in Koordinaten der Startkamera.
    up = Senkrechte des Raums (weg vom Boden), fwd = Fahrtrichtung (senkrecht zu up),
    right = rechts. Ohne Vorgabe ist fwd die Blickachse, auf den Boden projiziert."""

    def __init__(self, up, fwd=None):
        up = np.asarray(up, dtype=np.float64)
        up = up / np.linalg.norm(up)
        f = np.array([0.0, 0.0, 1.0]) if fwd is None else np.asarray(fwd, dtype=np.float64)
        f = f - (f @ up) * up
        self.up = up
        self.fwd = f / np.linalg.norm(f)
        self.right = np.cross(self.fwd, self.up)

    def heading(self, yaw: float) -> np.ndarray:
        return rot_axis(self.up, yaw) @ self.fwd

    def w2c(self, yaw: float, center: np.ndarray) -> np.ndarray:
        r_c2w = rot_axis(self.up, yaw)
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = r_c2w.T
        m[:3, 3] = -r_c2w.T @ center
        return m

    def pitch_up_deg(self) -> float:
        """Wie weit die Startkamera über die Waagerechte blickt (+ = nach oben)."""
        return math.degrees(math.asin(float(np.clip(self.up[2], -1.0, 1.0))))

    def roll_deg(self) -> float:
        """Seitliche Neigung der Raum-Senkrechten im Bild."""
        return math.degrees(math.atan2(self.up[0], -self.up[1]))

    def image_point(self, K: np.ndarray, d: np.ndarray):
        if d[2] <= 1e-9:
            return None
        return (float(K[0, 0] * d[0] / d[2] + K[0, 2]), float(K[1, 1] * d[1] / d[2] + K[1, 2]))


def ease(t: float) -> float:
    """Sanft anfahren und abbremsen (0..1 -> 0..1)."""
    return 0.5 - 0.5 * math.cos(math.pi * t)


def self_test(K: np.ndarray) -> None:
    """Drehrichtung, Frame 0 und waagerechtes Drehen prüfen – auch für eine schräge Senkrechte."""
    for up in (UP0, np.array([0.04, -0.99, 0.12])):
        fr = Frame(up)
        assert np.allclose(fr.w2c(0.0, np.zeros(3)), np.eye(4)), "Frame 0 ist nicht die Einheitsmatrix"
        assert abs(fr.fwd @ fr.up) < 1e-9, "Fahrtrichtung nicht parallel zum Boden"
        p = np.append(5.0 * fr.fwd, 1.0)                       # Punkt voraus in Fahrtrichtung
        x_cam = (fr.w2c(30.0, np.zeros(3)) @ p)[:3]
        assert K[0, 0] * x_cam[0] / x_cam[2] > 1.0, "Selbsttest Drehrichtung fehlgeschlagen"
        ex = rot_axis(fr.up, 30.0) @ np.array([1.0, 0.0, 0.0])   # Kamera-x-Achse nach dem Drehen
        assert abs(ex @ fr.up - fr.up[0]) < 1e-9, "Drehung kippt die Kamera gegen den Boden"
    assert np.allclose(Frame(UP0).fwd, [0, 0, 1]), "Vorwärtsrichtung ist nicht +z"


# --------------------------------------------------------------------------- Tiefe und Boden
def estimate_depth(image_path: str, H: int, W: int, da3_model_name: str, use_moge: bool):
    """Tiefe und Brennweite des Startbildes wie in lyra2_custom_traj_inference.py:
    DA3 (Einzelbild) und danach globale Skalierung der inversen Tiefe auf MoGe."""
    import cv2
    import torch

    if not torch.cuda.is_available():
        sys.exit("FEHLER: keine GPU sichtbar. In einem GPU-Job ausführen oder --no-depth für eine Vorschau nutzen.")
    sys.path.insert(0, os.getcwd())
    from lyra_2._src.inference.depth_utils import (  # noqa: E402
        load_da3_model,
        load_moge_model,
        moge_infer_depth_intrinsics,
    )
    from lyra_2._src.inference.lyra2_zoomgs_inference import _da3_infer_depth_intrinsics_single  # noqa: E402

    device = "cuda"
    bgr = cv2.imread(image_path)
    if bgr is None:
        sys.exit(f"FEHLER: Bild nicht lesbar: {image_path}")
    rgb_t = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def to_np(x):
        return np.asarray(x.detach().float().cpu().numpy() if hasattr(x, "detach") else x, dtype=np.float64)

    da3 = load_da3_model(da3_model_name=da3_model_name, da3_model_path_custom=None, device=device)
    da3.eval()
    with torch.no_grad():
        _, depth_hw, K_33, mask_hw = _da3_infer_depth_intrinsics_single(
            da3_model=da3, img_rgb_uint8=rgb_t, target_hw=(H, W)
        )
    depth, mask, K = to_np(depth_hw), to_np(mask_hw) > 0.5, to_np(K_33)
    del da3
    torch.cuda.empty_cache()

    moge_scale = None
    if use_moge:
        moge = load_moge_model(device)
        moge.eval()
        with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
            _, moge_depth, _, moge_mask = moge_infer_depth_intrinsics(
                moge, rgb_t, depth_pred_hw=(H, W), target_hw=(H, W)
            )
        md, mm = to_np(moge_depth), to_np(moge_mask) > 0.5
        valid = mask & mm
        if valid.sum() > 10:
            inv_da3 = 1.0 / (depth[valid] + 1e-6)
            inv_moge = 1.0 / (md[valid] + 1e-6)
            den = float((inv_da3 * inv_da3).sum())
            if den > 1e-8:
                s = float((inv_da3 * inv_moge).sum()) / den
                if s > 1e-6:
                    depth = depth / s
                    moge_scale = s
        del moge
        torch.cuda.empty_cache()
    return depth, mask, K, moge_scale


def fit_floor(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, bottom_frac: float = 0.55,
              step: int = 4, iters: int = 600, rel_thresh: float = 0.02, max_tilt: float = 35.0, seed: int = 0):
    """Bodenebene aus der Tiefenkarte (ähnlich Lyras --ground_plane_align, aber robuster):
    1. Oberflächennormale je Pixel aus Nachbarpunkten; nur Pixel im unteren Bildteil, deren
       Fläche annähernd waagerecht ist (Boden, Tischplatten) – Wände fallen so heraus.
    2. RANSAC-Ebene durch diese Punkte, danach Ausgleichsebene durch die Treffer.
    Tischplatten wären auch in Ordnung – gebraucht wird nur die Richtung der Senkrechten.
    Rückgabe: (Normale nach oben, Anteil Treffer) oder (None, Grund)."""
    H, W = depth.shape
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    P = np.stack([(uu - K[0, 2]) / K[0, 0] * depth, (vv - K[1, 2]) / K[1, 1] * depth, depth], axis=-1)
    good = mask & np.isfinite(depth) & (depth > 1e-4)
    s = step
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, s:-s] = P[:, 2 * s:] - P[:, : -2 * s]
    dy[s:-s, :] = P[2 * s:, :] - P[: -2 * s, :]
    nrm = np.cross(dx, dy)
    nl = np.linalg.norm(nrm, axis=-1)
    nrm = nrm / np.maximum(nl, 1e-12)[..., None]
    nb = np.zeros_like(good)                     # alle vier Nachbarn gültig
    nb[s:-s, s:-s] = good[s:-s, 2 * s:] & good[s:-s, : -2 * s] & good[2 * s:, s:-s] & good[: -2 * s, s:-s]
    cos_max = math.cos(math.radians(max_tilt))
    flat = nb & good & (nl > 1e-12) & (np.abs(nrm @ UP0) > cos_max)
    flat[: int(H * (1.0 - bottom_frac))] = False
    ys, xs = np.nonzero(flat)
    if len(ys) < 300:
        return None, "kaum waagerechte Flächen im unteren Bildteil"
    rng = np.random.default_rng(seed)
    if len(ys) > 40000:
        pick = rng.choice(len(ys), 40000, replace=False)
        ys, xs = ys[pick], xs[pick]
    Q = P[ys, xs]
    thr = rel_thresh * np.maximum(Q[:, 2], 1e-3)
    best, best_cnt = None, 0
    for _ in range(iters):
        a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        if abs(n @ UP0) < cos_max:          # nur annähernd waagerechte Ebenen
            continue
        inl = np.abs(Q @ n - n @ a) < thr
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best, best_cnt = inl, cnt
    if best is None or best_cnt < 0.2 * len(Q):
        return None, "keine durchgehende waagerechte Ebene gefunden"
    R = Q[best]
    cen = R.mean(axis=0)
    n = np.linalg.svd(R - cen, full_matrices=False)[2][-1]
    if n @ UP0 < 0:
        n = -n
    if -(n @ cen) <= 0:
        return None, "gefundene Ebene liegt über der Kamera"
    tilt = math.degrees(math.acos(float(np.clip(n @ UP0, -1.0, 1.0))))
    if tilt > max_tilt:
        return None, f"Ebene {tilt:.0f}° gegen die Bildsenkrechte geneigt"
    return n, best_cnt / len(Q)


def free_depth_toward(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, d: np.ndarray) -> float:
    """Median der Tiefe in einem Fenster um den Bildpunkt, auf den die Fahrt zielt."""
    H, W = depth.shape
    if d[2] <= 1e-6:
        return float(np.median(depth[mask]))
    u = K[0, 0] * d[0] / d[2] + K[0, 2]
    v = K[1, 1] * d[1] / d[2] + K[1, 2]
    x0, x1 = int(np.clip(u - 0.10 * W, 0, W - 1)), int(np.clip(u + 0.10 * W, 1, W))
    y0, y1 = int(np.clip(v - 0.15 * H, 0, H - 1)), int(np.clip(v + 0.15 * H, 1, H))
    box = np.zeros_like(mask)
    box[y0:y1, x0:x1] = True
    sel = mask & box
    return float(np.median(depth[sel])) if sel.sum() > 20 else float(np.median(depth[mask]))


def k_from_fov(H: int, W: int, fov_deg: float) -> np.ndarray:
    f = 0.5 * W / math.tan(math.radians(fov_deg) / 2.0)
    return np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# --------------------------------------------------------------------------- Fahrt
def parse_sequence(text: str) -> list[str]:
    tokens = [t.strip("\"'") for t in text.replace(",", " ").lower().split()]
    tokens = [t for t in tokens if t]
    tokens = ["zurueck" if t in ("zurück", "zuruck") else t for t in tokens]
    bad = [t for t in tokens if t not in TOKENS]
    if bad or not tokens:
        raise ValueError(f"unbekannte Bausteine {bad or '(leer)'}; erlaubt: {', '.join(TOKENS)}")
    return tokens


def build_segments(a, step_units: float) -> list[dict]:
    """Liste der Bewegungen. move: Strecke entlang der Fahrtrichtung (negativ = rückwärts),
    turn: Drehen auf einen Gierwinkel um die Raum-Senkrechte."""
    first = 1.0 if a.first == "left" else -1.0
    deg = a.turn_deg
    segs: list[dict] = []
    if a.pattern == "umschau":
        for s in range(a.stations):
            for target in (first * deg, 0.0, -first * deg, 0.0):
                segs.append({"kind": "turn", "frames": a.turn_frames, "target_yaw": target, "stop": s + 1})
            if s < a.stations - 1:
                segs.append({"kind": "move", "frames": a.move_frames, "distance": step_units, "stop": s + 1})
        return segs

    tokens = parse_sequence(a.sequence)
    z, stop, i = 0.0, 0, 0
    while i < len(tokens):
        t = tokens[i]
        if t in ("rein", "zurueck"):
            n = 1
            while i + n < len(tokens) and tokens[i + n] == t:
                n += 1
            dist = n * step_units * (1.0 if t == "rein" else -1.0)
            segs.append({"kind": "move", "frames": n * a.move_frames, "distance": dist, "token": t})
            z += dist
            i += n
            continue
        if t == "raus":
            if abs(z) > 1e-9:
                k = max(1, int(round(abs(z) / step_units)))
                segs.append({"kind": "move", "frames": k * a.move_frames, "distance": -z, "token": t})
                z = 0.0
            i += 1
            continue
        stop += 1
        targets = {"schwenk": (first * deg, 0.0, -first * deg, 0.0),
                   "links": (deg, 0.0), "rechts": (-deg, 0.0)}[t]
        for target in targets:
            segs.append({"kind": "turn", "frames": a.turn_frames, "target_yaw": target, "stop": stop})
        i += 1
    return segs


def render(segs: list[dict], fr: Frame):
    """Gierwinkel und Position pro Frame; merkt sich das Segment jedes Frames."""
    yaw, C = 0.0, np.zeros(3)
    yaws, centers, seg_of = [yaw], [C.copy()], [-1]
    for i, sg in enumerate(segs):
        n = int(sg["frames"])
        if sg["kind"] == "turn":
            y0, y1 = yaw, float(sg["target_yaw"])
            sg["from_yaw"], sg["to_yaw"] = y0, y1
            for k in range(1, n + 1):
                yaws.append(y0 + (y1 - y0) * ease(k / n))
                centers.append(C.copy())
                seg_of.append(i)
            yaw = y1
        else:
            d = fr.heading(yaw)
            C0 = C.copy()
            for k in range(1, n + 1):
                C = C0 + d * float(sg["distance"]) * ease(k / n)
                yaws.append(yaw)
                centers.append(C.copy())
                seg_of.append(i)
        sg["end_frame"] = len(yaws) - 1
        sg["start_frame"] = sg["end_frame"] - n
    return np.array(yaws), np.array(centers), np.array(seg_of)


def phrase(sg: dict) -> str:
    if sg["kind"] == "move":
        if sg["distance"] >= 0:
            return "moves slowly forward, deeper into the hall"
        return "slowly pulls back through the hall, still looking straight down the hall"
    y0, y1 = sg["from_yaw"], sg["to_yaw"]
    if abs(y1) > abs(y0):
        side = "left" if y1 > 0 else "right"
        return f"slowly pans to the {side}, revealing more of the same hall in the same style"
    return "pans back to look straight down the hall"


def chunk_table(n_frames: int, seg_of: np.ndarray, segs: list[dict]) -> list[dict]:
    starts = [0] + [1 + CHUNK * k for k in range(1, (n_frames - 1) // CHUNK)]
    table = []
    for ci, st in enumerate(starts):
        en = 80 if ci == 0 else st + CHUNK - 1
        frames = seg_of[st : en + 1]
        parts, seen = [], []
        for sid in frames:
            if sid >= 0 and sid not in seen:
                seen.append(int(sid))
        for sid in seen:
            if int((frames == sid).sum()) >= 15:
                parts.append(phrase(segs[sid]))
        if not parts:
            parts = ["stays still"]
        table.append({"chunk": ci, "start": int(st), "end": int(en), "motion": parts})
    return table


def motion_stats(yaws: np.ndarray, n_frames: int) -> dict:
    dy = np.abs(np.diff(yaws))
    per_chunk = []
    for k in range((n_frames - 1) // CHUNK):
        seg = yaws[k * CHUNK : (k + 1) * CHUNK + 1]
        per_chunk.append(float(seg.max() - seg.min()))
    return {
        "deg_per_frame_mean_while_turning": float(dy[dy > 1e-9].mean()) if (dy > 1e-9).any() else 0.0,
        "deg_per_frame_max": float(dy.max()) if len(dy) else 0.0,
        "max_yaw_range_per_chunk_deg": max(per_chunk) if per_chunk else 0.0,
    }


def save_preview(path: str, yaws, centers, segs, n_frames: int, info: dict, fr: Frame) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.4]})
    x, z = centers @ fr.right, centers @ fr.fwd          # Draufsicht in Raumachsen
    ax1.plot(x, z, color="#555", lw=1.5, zorder=1)
    span = max(float(np.ptp(z)), 0.5 * info["center_depth"], 1e-3)
    L = 0.18 * span
    cmap = plt.get_cmap("viridis")
    for i in range(0, n_frames, 10):
        d = fr.heading(float(yaws[i]))
        ax1.arrow(x[i], z[i], (d @ fr.right) * L, (d @ fr.fwd) * L, head_width=0.03 * span,
                  length_includes_head=True, color=cmap(i / max(n_frames - 1, 1)), alpha=0.85, zorder=2)
    label = "Station" if info["params"]["pattern"] == "umschau" else "Schwenk"
    labelled = set()
    for sg in segs:
        if sg["kind"] == "turn" and sg["stop"] not in labelled:
            labelled.add(sg["stop"])
            f = sg["start_frame"]
            ax1.annotate(f"{label} {sg['stop']}", (x[f], z[f]), textcoords="offset points", xytext=(12, -4), fontsize=9)
    ax1.plot([x[0]], [z[0]], "o", color="#1a7f37", zorder=3)
    ax1.annotate("Start/Ende" if abs(z[-1]) < 1e-6 else "Start", (x[0], z[0]), textcoords="offset points",
                 xytext=(-62, -4), fontsize=9, color="#1a7f37")
    ax1.set_xlabel("rechts +  [Szenen-Einheiten]")
    ax1.set_ylabel("vorwärts +  [Szenen-Einheiten]")
    ax1.set_title("Draufsicht: Weg und Blickrichtung (Farbe = Zeit)")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.grid(alpha=0.3)
    fr_idx = np.arange(n_frames)
    ax2.plot(fr_idx, yaws, color="#1f6feb", lw=2, label="Blickwinkel (° , + = links)")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Blickwinkel in Grad (+ links, − rechts)")
    ax3 = ax2.twinx()
    ax3.plot(fr_idx, z, color="#d1242f", lw=1.5, ls="--", label="vorwärts")
    ax3.set_ylabel("Strecke vorwärts [Szenen-Einheiten]", color="#d1242f")
    for b in [81 + CHUNK * k for k in range((n_frames - 1) // CHUNK - 1)]:
        ax2.axvline(b, color="#999", lw=0.8, ls=":")
    ax2.set_title(f"{n_frames} Frames = {(n_frames - 1) // CHUNK} Lyra-Abschnitte (gepunktet = Abschnittsgrenzen)")
    ax2.grid(alpha=0.3)
    p = info["params"]
    if p["pattern"] == "umschau":
        title = f"Umschau-Fahrt: {p['stations']} Stationen, ±{p['turn_deg']:g}°, Schritt {p['step']:g} × center_depth"
    else:
        title = f"Fahrt: {p['sequence']}  ·  Schritt {p['step']:g} × center_depth  ·  ±{p['turn_deg']:g}°"
    fl = info["floor"]
    floor_txt = (f"parallel zum Boden ({fl['method']}, Startbild blickt {fl['pitch_up_deg']:+.1f}° nach oben)"
                 if fl["method"] != "aus" else "entlang der Blickachse")
    fig.suptitle(f"{title}\nFahrt {floor_txt}  ·  center_depth = {info['center_depth']:.2f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- Hauptteil
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Kamerafahrt für Lyra 2.0 erzeugen")
    p.add_argument("--image", required=True, help="Startbild (dasselbe wie für Lyra)")
    p.add_argument("--outdir", required=True, help="Zielordner")
    p.add_argument("--pattern", choices=PATTERNS, default="folge",
                   help="folge = Fahrt aus --sequence (Standard), umschau = alte Fahrt mit 90°-Drehungen")
    p.add_argument("--sequence", nargs="+", default=[DEFAULT_SEQUENCE],
                   help=f"Bausteine der Fahrt: {', '.join(TOKENS)} (Standard: {DEFAULT_SEQUENCE})")
    p.add_argument("--step", "--in-depth", dest="step", type=float, default=0.5,
                   help="Strecke pro rein/zurueck als Vielfaches der center_depth (Standard 0.5 = Zoom-Stärke 0.5)")
    p.add_argument("--turn-deg", type=float, default=None,
                   help="Schwenkwinkel nach links/rechts in Grad (Standard: folge 45, umschau 90)")
    p.add_argument("--turn-frames", type=int, default=None,
                   help="Frames pro Schwenk, z. B. Mitte -> links (Standard: folge 80, umschau 60)")
    p.add_argument("--move-frames", type=int, default=80, help="Frames pro Schritt (Standard 80)")
    p.add_argument("--first", choices=["left", "right"], default="left", help="Beim Schwenk zuerst nach links oder rechts")
    p.add_argument("--stations", type=int, default=3, help="umschau: Anzahl Stationen (Standard 3)")
    p.add_argument("--floor", choices=["auto", "aus"], default="auto",
                   help="auto = parallel zum geschätzten Boden fahren (Standard), aus = entlang der Blickachse")
    p.add_argument("--vanishing-point", default=None,
                   help="Fahrtrichtung als Bildpunkt X,Y (Pixel im 832×480-Bild), ersetzt die Bodenschätzung")
    p.add_argument("--caption-file", default=None, help="Grundprompt (.txt) für captions_template.json")
    p.add_argument("--resolution", default="480,832", help="H,W wie in Lyra (Standard 480,832)")
    p.add_argument("--no-depth", action="store_true", help="Ohne GPU: center_depth = 1, Brennweite aus --fov (nur Vorschau)")
    p.add_argument("--fov", type=float, default=60.0, help="Horizontaler Bildwinkel für --no-depth (Grad)")
    p.add_argument("--no-moge", action="store_true", help="Tiefe nicht auf MoGe skalieren (nur wenn Lyra mit --no-use_moge_scale läuft)")
    p.add_argument("--da3-model", default=DEFAULT_DA3)
    p.add_argument("--max-travel", type=float, default=0.6,
                   help="Sicherheitsgrenze: tiefster Punkt höchstens dieser Anteil der Tiefe in Fahrtrichtung (Standard 0.6)")
    a = p.parse_args(argv)
    a.sequence = " ".join(a.sequence)

    for key, val in DEFAULTS[a.pattern].items():
        if getattr(a, key) is None:
            setattr(a, key, val)
    if a.turn_frames < 2 or a.move_frames < 2 or a.step <= 0:
        p.error("--turn-frames und --move-frames müssen mindestens 2 sein, --step größer 0")
    if a.pattern == "umschau" and a.stations < 1:
        p.error("--stations muss mindestens 1 sein")
    if a.pattern == "folge":
        try:
            parse_sequence(a.sequence)
        except ValueError as exc:
            p.error(f"--sequence: {exc}")
    H, W = (int(v) for v in a.resolution.split(","))
    os.makedirs(a.outdir, exist_ok=True)

    # Tiefe und Brennweite
    if a.no_depth:
        depth, mask, K, moge_scale = None, None, k_from_fov(H, W, a.fov), None
        center_depth = 1.0
        depth_source = f"keine (Vorschau, center_depth = 1, Bildwinkel {a.fov:g}°)"
    else:
        depth, mask, K, moge_scale = estimate_depth(a.image, H, W, a.da3_model, use_moge=not a.no_moge)
        if mask.sum() < 100:
            sys.exit("FEHLER: Tiefenschätzung ohne gültige Pixel")
        center_depth = float(np.quantile(depth[mask], 0.25))       # wie Lyras Zoom-Modus
        depth_source = f"DA3 ({a.da3_model})" + (" + MoGe-Skalierung" if moge_scale else "")
    self_test(K)

    # Raumachsen: Senkrechte und Fahrtrichtung
    warnings: list[str] = []
    floor = {"method": "aus"}
    fr = Frame(UP0)
    if a.vanishing_point:
        try:
            u, v = (float(t) for t in a.vanishing_point.split(","))
        except ValueError:
            p.error("--vanishing-point erwartet X,Y, z. B. 440,290")
        d = np.linalg.inv(K) @ np.array([u, v, 1.0])
        d /= np.linalg.norm(d)
        up = UP0 - (UP0 @ d) * d
        fr = Frame(up, fwd=d)
        floor = {"method": "Fluchtpunkt"}
    elif a.floor == "auto":
        if depth is None:
            warnings.append("ohne Tiefe keine Bodenschätzung – Fahrt entlang der Blickachse (nur Vorschau)")
        else:
            n, q = fit_floor(depth, mask, K)
            if n is None:
                warnings.append(f"Bodenebene nicht gefunden ({q}) – Fahrt entlang der Blickachse")
            else:
                fr = Frame(n)
                floor = {"method": "Bodenebene", "inlier_ratio": float(q)}
    floor.update({
        "up_in_camera0": fr.up.tolist(),
        "travel_direction_in_camera0": fr.fwd.tolist(),
        "pitch_up_deg": fr.pitch_up_deg(),
        "roll_deg": fr.roll_deg(),
        "travel_image_point": fr.image_point(K, fr.fwd),
    })
    if floor["method"] != "aus" and abs(floor["pitch_up_deg"]) > 20:
        warnings.append(f"Startbild blickt laut Schätzung {floor['pitch_up_deg']:+.0f}° nach oben – bitte Vorschau prüfen")

    free_depth = free_depth_toward(depth, mask, K, fr.fwd) if depth is not None else float("inf")
    step_units = a.step * center_depth
    segs = build_segments(a, step_units)
    if not segs:
        p.error("die Fahrt enthält keine Bewegung")
    yaws, centers, seg_of = render(segs, fr)

    # Sicherheitsgrenze: nicht tiefer hinein als max_travel × Tiefe in Fahrtrichtung
    deepest = float((centers @ fr.fwd).max())
    if math.isfinite(free_depth) and deepest > a.max_travel * free_depth > 0:
        f = a.max_travel * free_depth / deepest
        for sg in segs:
            if sg["kind"] == "move":
                sg["distance"] *= f
        yaws, centers, seg_of = render(segs, fr)
        warnings.append(f"tiefster Punkt {deepest:.2f} > {a.max_travel:g} × Tiefe in Fahrtrichtung ({free_depth:.2f}); "
                        f"alle Strecken auf {f:.0%} gekürzt (--max-travel erhöhen, um tiefer zu fahren)")

    raw = len(yaws)
    n_frames = 1 + CHUNK * max(1, math.ceil((raw - 1) / CHUNK))
    pad = n_frames - raw
    if pad:
        yaws = np.concatenate([yaws, np.repeat(yaws[-1:], pad)])
        centers = np.concatenate([centers, np.repeat(centers[-1:], pad, axis=0)])
        seg_of = np.concatenate([seg_of, np.full(pad, -1)])
        warnings.append(f"{pad} Frames Stillstand am Ende angehängt (Länge muss 1 + 80·k sein)")
    stats = motion_stats(yaws, n_frames)
    if stats["deg_per_frame_max"] > EXAMPLE_MAX_DEG_PER_FRAME:
        warnings.append(f"Drehung bis {stats['deg_per_frame_max']:.2f}°/Frame – schneller als Lyras Beispielfahrten "
                        f"(max. {EXAMPLE_MAX_DEG_PER_FRAME}°/Frame); --turn-frames erhöhen oder --turn-deg verkleinern")
    stats["height_change_max"] = float(np.abs(centers @ fr.up).max())     # 0 = Kamera bleibt auf Augenhöhe

    w2c = np.stack([fr.w2c(float(y), c) for y, c in zip(yaws, centers)]).astype(np.float32)
    intr = np.repeat(K[None].astype(np.float32), n_frames, axis=0)
    np.savez(os.path.join(a.outdir, "trajectory.npz"), w2c=w2c, intrinsics=intr,
             image_height=np.int64(H), image_width=np.int64(W))

    # Prompt pro Abschnitt
    chunks = chunk_table(n_frames, seg_of, segs)
    base = ""
    if a.caption_file and a.caption_file.endswith(".txt") and os.path.isfile(a.caption_file):
        with open(a.caption_file, encoding="utf-8") as fh:
            base = " ".join(fh.read().split())
    captions = {}
    for ch in chunks:
        sentence = "The camera " + ", then ".join(ch["motion"]) + "."     # Satzbau wie in Lyras Beispiel-Captions
        captions[str(ch["start"])] = (base + " " + sentence).strip()
    with open(os.path.join(a.outdir, "captions_template.json"), "w", encoding="utf-8") as fh:
        json.dump(captions, fh, indent=2, ensure_ascii=False)

    params = {"pattern": a.pattern, "step": a.step, "turn_deg": a.turn_deg, "turn_frames": a.turn_frames,
              "move_frames": a.move_frames, "first": a.first, "floor": a.floor,
              "vanishing_point": a.vanishing_point, "resolution": [H, W], "max_travel": a.max_travel,
              "no_depth": a.no_depth, "fov_if_no_depth": a.fov}
    if a.pattern == "folge":
        params["sequence"] = " ".join(parse_sequence(a.sequence))
    else:
        params["stations"] = a.stations
    info = {
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "image": os.path.abspath(a.image),
        "params": params,
        "depth_source": depth_source,
        "moge_scale": moge_scale,
        "center_depth": center_depth,
        "free_depth_ahead": free_depth if math.isfinite(free_depth) else None,
        "step_units": step_units,
        "floor": floor,
        "deepest_forward_units": float((centers @ fr.fwd).max()),
        "final_forward_units": float(centers[-1] @ fr.fwd),
        "rotation": stats,
        "intrinsics": K.tolist(),
        "frames": n_frames,
        "lyra_chunks": len(chunks),
        "padding_frames": pad,
        "duration_s_at_16fps": n_frames / 16.0,
        "segments": [{k: v for k, v in sg.items()} for sg in segs],
        "chunks": chunks,
        "warnings": warnings,
        "convention": "OpenCV (x rechts, y unten, z vorwärts), w2c, Welt = Startkamera, Frame 0 = Einheitsmatrix, "
                      "Gierwinkel + = links (Drehung um die Raum-Senkrechte floor.up_in_camera0)",
        "lyra_hint": f"--trajectory_path trajectory.npz --num_frames {n_frames} --pose_scale 1.0",
    }
    with open(os.path.join(a.outdir, "trajectory_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, ensure_ascii=False)
    has_preview = save_preview(os.path.join(a.outdir, "trajectory_preview.png"), yaws, centers, segs, n_frames, info, fr)

    what = params.get("sequence", a.pattern)
    print(f"Kamerafahrt ({what}): {n_frames} Frames = {len(chunks)} Abschnitte = {n_frames / 16:.0f} s bei 16 fps")
    print(f"Tiefe: {depth_source}; center_depth = {center_depth:.3f}"
          + (f", Tiefe in Fahrtrichtung = {free_depth:.3f}" if math.isfinite(free_depth) else ""))
    if floor["method"] == "aus":
        print("Fahrtrichtung: entlang der Blickachse")
    elif floor["method"] == "Fluchtpunkt":
        pt = floor["travel_image_point"]
        print(f"Fahrtrichtung: auf den vorgegebenen Bildpunkt (Fluchtpunkt) ({pt[0]:.0f}, {pt[1]:.0f})")
    else:
        pt = floor["travel_image_point"]
        extra = f", {floor['inlier_ratio']:.0%} Treffer" if "inlier_ratio" in floor else ""
        print(f"Fahrtrichtung: parallel zum Boden ({floor['method']}{extra}); Startbild blickt "
              f"{floor['pitch_up_deg']:+.1f}° nach oben, Seitenneigung {floor['roll_deg']:+.1f}°; "
              f"Fahrt zielt auf Bildpunkt ({pt[0]:.0f}, {pt[1]:.0f})")
    print(f"Tiefster Punkt: {info['deepest_forward_units']:.3f} Einheiten vorwärts, Ende bei {info['final_forward_units']:.3f}")
    print(f"Drehung: höchstens {stats['deg_per_frame_max']:.2f}°/Frame, höchstens "
          f"{stats['max_yaw_range_per_chunk_deg']:.0f}° pro Abschnitt")
    for wmsg in warnings:
        print("Hinweis:", wmsg)
    print("Abschnitte:")
    for ch in chunks:
        print(f"  {ch['chunk']:2d}  Frames {ch['start']:4d}-{ch['end']:4d}: " + ", dann ".join(ch["motion"]))
    print("Gespeichert in", os.path.abspath(a.outdir) + (" (inkl. Vorschau-Grafik)" if has_preview else ""))
    print(f"NUM_FRAMES={n_frames}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
