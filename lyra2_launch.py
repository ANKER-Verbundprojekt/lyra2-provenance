#!/usr/bin/env python
"""
lyra2_launch.py – startet Lyras Inferenz-Skripte unverändert, mit ein paar Zusätzen

  1. Gedächtnis-Video im Traj-Modus
     Lyra projiziert vor jedem 80-Frame-Abschnitt sein 3D-Gedächtnis in die neuen
     Kamerapositionen ("warp_video"; schwarz = dort weiß das Modell noch nichts).
     Der Zoom-Modus speichert das als <Bild>/zoom_in.mp4 und zoom_out.mp4,
     lyra2_custom_traj_inference.py wirft es weg. Hier wird es zusätzlich als
     <Ausgabeordner>/<Bild>_gedaechtnis.mp4 gespeichert (oben Gedächtnis, unten Ergebnis,
     dazu <Bild>_gedaechtnis_stride8.mp4 mit jedem 8. Frame).

  2. Eigener Negativ-Prompt (optional)
     Lyra lädt als Negativ-Prompt die Einbettung eines leeren Textes
     (checkpoints/text_encoder/negative_prompt.pt). Mit --negative-prompt-file wird
     stattdessen der Text aus der Datei mit Lyras eigenem Text-Encoder (umT5) eingebettet.
     Wirkt nur ohne --use_dmd: der schnelle DMD-Modus rechnet ohne Negativ-Prompt.

  3. Zoom parallel zum Boden (optional, nur zoom)
     Lyras Zoom fährt entlang der Blickachse. Blickt das Bild leicht nach oben (Fluchtpunkt
     unter der Bildmitte), steigt die Kamera dabei Richtung Decke. Mit --travel-point X,Y
     fahren Zoom-in und Zoom-out stattdessen auf den Bildpunkt X,Y zu bzw. von ihm weg
     (den Fluchtpunkt der Halle); die Blickrichtung der Kamera bleibt unverändert.

  4. Herkunft jedes Bildteils (optional, --herkunft)
     Nach der Generierung wird das Originalbild mit Lyras Tiefenkarte in jede Kameraposition
     projiziert. Ergebnis neben dem Video: <Video>_herkunft.mp4 (oben eingefärbt: orange = aus dem
     Original, blau = von Lyra erzeugt; unten das Ergebnis), dazu .csv, .png und .npz mit den
     Masken. Beim Zoom zusätzlich je Richtung <Bild>/zoom_in_herkunft.mp4 usw. Rechnet
     lyra2_herkunft.py (muss neben diesem Skript liegen).

  An Lyra selbst wird nichts verändert; alle Lyra-Argumente stehen nach "--".

Aufruf (im Ordner Lyra-2, Lyra-Environment aktiv):
  python ~/lyra2/lyra2_launch.py traj [--negative-prompt-file NEG.txt] [--herkunft] -- --input_image_path ... (Lyra-Argumente)
  python ~/lyra2/lyra2_launch.py zoom [--negative-prompt-file NEG.txt] [--travel-point X,Y] [--herkunft] -- --input_image_path ...
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
import traceback

MODULES = {
    "zoom": "lyra_2._src.inference.lyra2_zoomgs_inference",
    "traj": "lyra_2._src.inference.lyra2_custom_traj_inference",
}
NEG_FILE_SUFFIX = "text_encoder/negative_prompt.pt"


def say(msg: str) -> None:
    print(f"[lyra2_launch] {msg}", flush=True)


def install_negative_prompt(text: str, offloaded: bool) -> None:
    """torch.load so umleiten, dass beim Laden von negative_prompt.pt die Einbettung
    des eigenen Textes zurückkommt (gleiche Form und Datentyp wie das Original)."""
    import torch

    orig_load = torch.load

    def patched_load(f, *args, **kwargs):
        obj = orig_load(f, *args, **kwargs)
        if not isinstance(f, (str, os.PathLike)):
            return obj
        if not os.fspath(f).replace("\\", "/").endswith(NEG_FILE_SUFFIX):
            return obj
        from lyra_2._src.inference import get_t5_emb

        ref = obj["t5_text_embeddings"]
        with torch.no_grad():
            if offloaded:
                emb = get_t5_emb.get_umt5_embedding_offloaded(text, device="cuda")
            else:
                emb = get_t5_emb.get_umt5_embedding(text, device="cuda")
        emb = emb.detach().to(device=ref.device, dtype=ref.dtype)
        if emb.shape != ref.shape:
            if emb.dim() == ref.dim() + 1 and emb.shape[0] == 1:
                emb = emb[0]
            elif emb.dim() + 1 == ref.dim():
                emb = emb.unsqueeze(0)
        if emb.shape != ref.shape:
            raise RuntimeError(f"Negativ-Prompt hat Form {tuple(emb.shape)}, erwartet {tuple(ref.shape)}")
        new = dict(obj)
        new["t5_text_embeddings"] = emb
        say(f"eigener Negativ-Prompt eingesetzt ({len(text)} Zeichen, Form {tuple(emb.shape)}, {emb.dtype})")
        return new

    torch.load = patched_load


def install_memory_video_saver() -> None:
    """run_lyra2_sample umhüllen: nach der Generierung zusätzlich das Gedächtnis-Video speichern
    (dieselbe Funktion und Anordnung wie im Zoom-Modus)."""
    import lyra_2._src.inference.lyra2_ar_inference as ar

    orig_run = ar.run_lyra2_sample

    def wrapped(model, data_batch, args, *a, **kw):
        res = orig_run(model, data_batch, args, *a, **kw)
        try:
            if isinstance(res, dict) and res.get("warp_video") is not None and res.get("video") is not None:
                prefix = str(kw.get("log_prefix") or "video")
                base = prefix[: -len("_custom_traj")] if prefix.endswith("_custom_traj") else prefix
                path = os.path.join(args.output_path, f"{base}_gedaechtnis.mp4")
                ar.save_output([res["warp_video"], res["video"]], path)
                say(f"Gedächtnis-Video gespeichert: {path}")
            else:
                say("kein Gedächtnis-Video im Ergebnis (warp_video fehlt)")
        except Exception as exc:  # das eigentliche Video soll trotzdem gespeichert werden
            say(f"Gedächtnis-Video konnte nicht gespeichert werden: {exc!r}")
        return res

    ar.run_lyra2_sample = wrapped


def install_travel_direction(u: float, v: float) -> None:
    """build_camera_trajectory umhüllen: die Verschiebung der Kamera wird so gedreht, dass
    die Fahrt statt entlang der Blickachse auf den Bildpunkt (u, v) zielt. Die Ausrichtung
    der Kamera (wohin sie schaut) bleibt wie bei Lyra."""
    import numpy as np
    import torch
    import lyra_2._src.inference.camera_traj_utils as ctu

    orig_build = ctu.build_camera_trajectory

    def align(d: np.ndarray) -> np.ndarray:
        """Drehung, die die Blickachse (0, 0, 1) auf d abbildet."""
        k = np.array([-d[1], d[0], 0.0])           # (0,0,1) × d
        s, c = float(np.linalg.norm(k)), float(d[2])
        if s < 1e-12:
            return np.eye(3)
        kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        return np.eye(3) + kx + kx @ kx * ((1.0 - c) / (s * s))

    def wrapped(initial_w2c_44, K_33, center_depth, video_len, trajectory, direction, strength, *a, **kw):
        w2cs, Ks = orig_build(initial_w2c_44, K_33, center_depth, video_len, trajectory, direction, strength, *a, **kw)
        W = np.asarray(w2cs.detach().cpu().numpy(), dtype=np.float64)
        K = np.asarray(K_33.detach().cpu().numpy(), dtype=np.float64)
        d = np.linalg.inv(K) @ np.array([u, v, 1.0])
        d /= np.linalg.norm(d)
        Ra = align(d)
        R, t = W[:, :3, :3], W[:, :3, 3]
        C = -np.einsum("nji,nj->ni", R, t)               # Kamerazentren
        Cn = C[0] + (C - C[0]) @ Ra.T                    # Verschiebung in Fahrtrichtung drehen
        W[:, :3, 3] = -np.einsum("nij,nj->ni", R, Cn)
        out = torch.from_numpy(W.astype(np.float32)).to(device=w2cs.device, dtype=w2cs.dtype)
        tilt = float(np.degrees(np.arccos(np.clip(d[2], -1.0, 1.0))))
        say(f"Zoom ({direction}, Stärke {strength}): Fahrt zielt auf Bildpunkt ({u:.0f}, {v:.0f}), "
            f"{tilt:.1f}° neben der Blickachse")
        return out, Ks

    ctu.build_camera_trajectory = wrapped


def _rang0() -> bool:
    """Bei mehreren GPUs (context parallel) nur auf Rang 0 speichern."""
    try:
        import torch.distributed as dist

        return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        return True


def install_herkunft() -> None:
    """run_lyra2_sample umhüllen: vorher Tiefe und Kameras der Fahrt merken, danach für jeden Frame
    bestimmen, welche Teile aus dem Originalbild stammen (Berechnung in lyra2_herkunft.py)."""
    import lyra_2._src.inference.lyra2_ar_inference as ar

    hier = os.path.dirname(os.path.abspath(__file__))
    if hier not in sys.path:
        sys.path.insert(0, hier)
    import lyra2_herkunft as hk

    orig_run = ar.run_lyra2_sample
    sammler = hk.Sammler()

    def wrapped(model, data_batch, args, *a, **kw):
        kam = None
        try:
            kam = hk.kameras_aus_batch(data_batch)
        except Exception as exc:
            say(f"Herkunft: Tiefe/Kameras nicht lesbar ({exc!r}) – wird übersprungen")
        res = orig_run(model, data_batch, args, *a, **kw)
        if kam is not None and isinstance(res, dict) and res.get("video") is not None and _rang0():
            try:
                hk.nach_generierung(res, kam, args, str(kw.get("log_prefix") or "video"), sammler)
            except Exception as exc:  # das eigentliche Video soll trotzdem gespeichert werden
                say(f"Herkunft konnte nicht berechnet werden: {exc!r}")
                traceback.print_exc()
            finally:
                try:                  # GPU-Speicher für die nächste Generierung freigeben
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        return res

    ar.run_lyra2_sample = wrapped


def main() -> None:
    argv = sys.argv[1:]
    if "--" in argv:
        cut = argv.index("--")
        own, lyra_args = argv[:cut], argv[cut + 1 :]
    else:
        own, lyra_args = argv, []
    p = argparse.ArgumentParser(description="Lyra-Inferenz mit Gedächtnis-Video, eigenem Negativ-Prompt, Zoom-Richtung und Herkunft")
    p.add_argument("mode", choices=sorted(MODULES), help="zoom = lyra2_zoomgs_inference, traj = lyra2_custom_traj_inference")
    p.add_argument("--negative-prompt-file", default=None, help="Textdatei mit dem Negativ-Prompt (leer lassen = Lyras Standard)")
    p.add_argument("--no-memory-video", action="store_true", help="traj: kein Gedächtnis-Video speichern")
    p.add_argument("--travel-point", default=None,
                   help="zoom: Fahrtrichtung als Bildpunkt X,Y (z. B. Fluchtpunkt der Halle) statt entlang der Blickachse")
    p.add_argument("--herkunft", action="store_true",
                   help="für jeden Frame speichern, welche Teile aus dem Originalbild stammen (orange) und welche Lyra erzeugt hat (blau)")
    a = p.parse_args(own)

    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())          # Lyra-2-Ordner (die Skripte nutzen relative Pfade)
    if not os.path.isdir("checkpoints"):
        say("Warnung: kein Ordner 'checkpoints' hier – bitte im Ordner Lyra-2 starten")

    if a.negative_prompt_file:
        with open(a.negative_prompt_file, encoding="utf-8") as fh:
            text = " ".join(fh.read().split())
        if not text:
            say("Negativ-Prompt-Datei ist leer – Lyras Standard wird benutzt")
        elif "--use_dmd" in lyra_args:
            say("Hinweis: mit --use_dmd (fast) rechnet Lyra ohne Negativ-Prompt – Datei wird ignoriert")
        else:
            install_negative_prompt(text, offloaded="--offload_when_prompt" in lyra_args)
    if a.mode == "traj" and not a.no_memory_video:
        install_memory_video_saver()
    if a.herkunft:
        install_herkunft()
    if a.travel_point:
        if a.mode != "zoom":
            say("Hinweis: --travel-point gilt nur für zoom – im traj-Modus legt make_trajectory.py die Richtung fest")
        else:
            try:
                u, v = (float(x) for x in a.travel_point.split(","))
            except ValueError:
                p.error("--travel-point erwartet X,Y, z. B. 445,295")
            install_travel_direction(u, v)

    module = MODULES[a.mode]
    say(f"starte {module}")
    sys.argv = [module] + lyra_args
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
