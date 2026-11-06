#!/usr/bin/env python
"""
lyra2_herkunft.py – woher stammt jeder Teil eines Bildes: aus dem Originalbild oder von Lyra erfunden?

Farben (Okabe-Ito, auch bei Farbsehschwäche gut unterscheidbar):
  orange #E69F00  stammt aus dem Originalbild (warm wie das Aquarell)
  blau   #0072B2  von Lyra neu erzeugt (kühl, die Maschine)

1) Frames – während der Generierung:  python lyra2_launch.py zoom|traj --herkunft -- ...
   Das Originalbild wird mit seiner Tiefenkarte in jede Kameraposition der Fahrt projiziert – mit
   derselben Geometrie, mit der Lyra sein Gedächtnis aufbaut. Wo es landet, zeigt der Frame Inhalt
   des Originals, auch weit hinten in der Halle, wo es immer kleiner wird. Alles andere hat Lyra
   erzeugt: die schwarzen Stellen im Gedächtnis-Video genauso wie Teile, die Lyra aus früher
   erfundenen Frames übernimmt.
     <Video>_herkunft.mp4   oben eingefärbt, unten das Ergebnis; Balken am Bildrand = Original-Anteil
     <Video>_herkunft.csv   pro Frame: Anteil der Bildfläche aus dem Original und dessen Detailanteil
     <Video>_herkunft.png   dasselbe als Diagramm
     <Video>_herkunft.npz   die Masken (original_bits, detail_halb, original_frames, …)
   Detailanteil: Fährt die Kamera näher heran, wird das Original vergrößert und Lyra erfindet die
   feinen Details. 1 = so groß wie im Original oder kleiner, 0.25 = doppelt so nah, 0.11 = dreimal so nah.

2) Gaussian Splats – nach der 3D-Rekonstruktion:
     python lyra2_herkunft.py <Rekonstruktionsordner> [--video <Video>] [Optionen]
   Ein Splat gilt als Original, wenn er aus der Kamera des Originalbildes zu sehen ist (Tiefentest
   gegen die gerenderte Tiefe, Spielraum --toleranz). Ergebnis in <Rekonstruktionsordner>/herkunft/:
     reconstructed_scene_herkunft.ply  leicht eingefärbt, dazu je Splat die Eigenschaften
                                       herkunft (1 = Original, 0 = generiert) und detail (0 … 1)
     gs_trajectory_herkunft.mp4        Kamerafahrt durch die eingefärbte Szene, darunter die normale
     video_herkunft_3d.mp4             das generierte Video, eingefärbt nach den Splats (mit Verdeckung)
     herkunft_splats.json              Zahlen und Einstellungen
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

FARBE_ORIGINAL = (230, 159, 0)       # Okabe-Ito-Orange #E69F00
FARBE_GENERIERT = (0, 114, 178)      # Okabe-Ito-Blau   #0072B2
STAERKE_ORIGINAL = 0.25              # wie stark eingefärbt wird (0 = gar nicht, 1 = reine Farbe)
STAERKE_GENERIERT = 0.45
SH_C0 = 0.28209479177387814          # Grundfarbe eines Splats: rgb = 0.5 + SH_C0 * f_dc
BILDENDUNGEN = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


def say(msg: str) -> None:
    print(f"[herkunft] {msg}", flush=True)


def _zahl(n) -> str:
    """1234567 -> 1.234.567"""
    return f"{int(n):,}".replace(",", ".")


def _farbe01(rgb) -> np.ndarray:
    return np.asarray(rgb, dtype=np.float32) / 255.0


def _geraet(name: str | None = None):
    import torch

    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
#  1) Frames: das Original in jede Kameraposition projizieren
# =============================================================================
def frame_herkunft(depth0, K0, w2c0, w2cs, Ks, *, device=None, batch=8, max_stufe=6, tiefensprung=0.05):
    """Projiziert das Originalbild (Tiefe depth0 [H,W], Kamera K0/w2c0) in die Kameras w2cs [T,4,4], Ks [T,3,3].

    Rückgabe (numpy): original [T,H,W] bool – zeigt dieser Bildpunkt Inhalt des Originals?
                      detail   [T,H,W] float16 – Anteil der Bildauflösung, den das Original dort liefert.
    Jeder Bildpunkt des Originals deckt im Ziel so viel Fläche ab, wie seine Nachbarn auseinanderrücken
    (vergrößert = größere Fläche). Dadurch entstehen beim Hineinfahren keine Risse zwischen den Punkten.
    Es gewinnt jeweils der vorderste Punkt (Verdeckung innerhalb des Originals).
    """
    import torch
    import torch.nn.functional as F

    dev = _geraet(device)
    f32 = dict(device=dev, dtype=torch.float32)
    d0 = torch.as_tensor(np.asarray(depth0, dtype=np.float32), **f32)
    H, W = (int(s) for s in d0.shape)
    K0_t = torch.as_tensor(np.asarray(K0, dtype=np.float64), device=dev)
    w2c0_t = torch.as_tensor(np.asarray(w2c0, dtype=np.float64), device=dev)
    w2cs_t = torch.as_tensor(np.asarray(w2cs, dtype=np.float32), **f32)
    Ks_t = torch.as_tensor(np.asarray(Ks, dtype=np.float32), **f32)
    T = int(w2cs_t.shape[0])

    with torch.no_grad():
        gueltig = torch.isfinite(d0) & (d0 > 0)
        z0 = torch.where(gueltig, d0, torch.zeros_like(d0))
        ys, xs = torch.meshgrid(torch.arange(H, **f32), torch.arange(W, **f32), indexing="ij")
        strahl = torch.stack([xs, ys, torch.ones_like(xs)], -1) @ torch.linalg.inv(K0_t).to(torch.float32).T
        c2w0 = torch.linalg.inv(w2c0_t).to(torch.float32)
        Pw = (strahl * z0[..., None]) @ c2w0[:3, :3].T + c2w0[:3, 3]         # Weltpunkte [H,W,3]
        del strahl, xs, ys

        def stetig(a, b):  # Nachbarn auf derselben Fläche (kein Tiefensprung)?
            return (a > 0) & (b > 0) & ((a - b).abs() <= tiefensprung * torch.minimum(a, b))

        sx = stetig(z0[:, 1:], z0[:, :-1])                                     # [H,W-1]
        sy = stetig(z0[1:, :], z0[:-1, :])                                     # [H-1,W]
        f0 = float(K0_t[0, 0])
        zmin = 1e-4 * float(z0[gueltig].median()) if bool(gueltig.any()) else 1e-6
        nan = float("nan")

        original = np.zeros((T, H, W), dtype=bool)
        detail = np.zeros((T, H, W), dtype=np.float16)
        for s in range(0, T, batch):
            e = min(T, s + batch)
            b = e - s
            R, t = w2cs_t[s:e, :3, :3], w2cs_t[s:e, :3, 3]
            K = Ks_t[s:e]
            Xc = torch.einsum("bij,hwj->bhwi", R, Pw) + t[:, None, None, :]
            z = Xc[..., 2]
            ok = gueltig[None] & (z > zmin)
            zs = torch.where(ok, z, torch.ones_like(z))
            u = (K[:, 0, 0, None, None] * Xc[..., 0] + K[:, 0, 1, None, None] * Xc[..., 1]) / zs + K[:, 0, 2, None, None]
            v = K[:, 1, 1, None, None] * Xc[..., 1] / zs + K[:, 1, 2, None, None]
            del Xc
            ok = ok & torch.isfinite(u) & torch.isfinite(v)

            # Wie weit rücken die Nachbarn im Ziel auseinander? (rechts bzw. unten, sonst links bzw. oben)
            m_iso = (K[:, 0, 0, None, None] / zs) * (z0.clamp(min=zmin) / f0)[None]
            okx = sx[None] & ok[:, :, 1:] & ok[:, :, :-1]
            oky = sy[None] & ok[:, 1:, :] & ok[:, :-1, :]
            pad_x = torch.full((b, H, 1), nan, **f32)
            pad_y = torch.full((b, 1, W), nan, **f32)

            def nachbar(d, okd, pad, dim):
                d = torch.where(okd, d, torch.full_like(d, nan))
                vor, nach = torch.cat([d, pad], dim), torch.cat([pad, d], dim)
                return torch.where(torch.isnan(vor), nach, vor)

            exu = nachbar(u[:, :, 1:] - u[:, :, :-1], okx, pad_x, 2)
            exv = nachbar(v[:, :, 1:] - v[:, :, :-1], okx, pad_x, 2)
            eyu = nachbar(u[:, 1:, :] - u[:, :-1, :], oky, pad_y, 1)
            eyv = nachbar(v[:, 1:, :] - v[:, :-1, :], oky, pad_y, 1)
            exu = torch.where(torch.isnan(exu), m_iso, exu)
            exv = torch.nan_to_num(exv, nan=0.0)
            eyu = torch.nan_to_num(eyu, nan=0.0)
            eyv = torch.where(torch.isnan(eyv), m_iso, eyv)
            flaeche = (exu * eyv - exv * eyu).abs()
            spanne = 1.05 * torch.maximum(torch.sqrt(exu * exu + exv * exv), torch.sqrt(eyu * eyu + eyv * eyv))
            del exu, exv, eyu, eyv, m_iso
            stufe = torch.ceil(torch.log2(torch.nan_to_num(spanne, nan=1.0).clamp(min=1.0))).clamp(0, max_stufe).to(torch.int64)
            det = (1.0 / torch.nan_to_num(flaeche, nan=1.0).clamp(min=1e-6)).clamp(max=1.0)
            innen = ok & (u >= -0.5) & (u < W - 0.5) & (v >= -0.5) & (v < H - 0.5)

            # Punkte in Zellen der passenden Größe (1, 2, 4, … Pixel) eintragen. Bedeckt ist, was irgendein
            # Original-Punkt abdeckt (Zellen weich hochskaliert, damit grobe Zellen keine Treppen bilden);
            # den Detailanteil liefert jeweils der vorderste Punkt.
            bedeckt = torch.zeros((b, H, W), dtype=torch.bool, device=dev)
            zbest = torch.full((b, H, W), float("inf"), **f32)
            dbest = torch.zeros((b, H, W), **f32)
            bidx = torch.arange(b, device=dev).view(b, 1, 1).expand(b, H, W)
            for L in range(max_stufe + 1):
                sel = innen & (stufe == L)
                if not bool(sel.any()):
                    continue
                c = 1 << L
                cH, cW = -(-H // c), -(-W // c)
                ci = torch.floor((v[sel] + 0.5) / c).to(torch.int64).clamp_(0, cH - 1)
                cj = torch.floor((u[sel] + 0.5) / c).to(torch.int64).clamp_(0, cW - 1)
                idx = (bidx[sel] * cH + ci) * cW + cj
                zp = z[sel]
                zb = torch.full((b * cH * cW,), float("inf"), **f32)
                zb.scatter_reduce_(0, idx, zp, reduce="amin", include_self=True)
                gew = zp <= zb[idx]
                db = torch.zeros((b * cH * cW,), **f32)
                db.scatter_reduce_(0, idx[gew], det[sel][gew], reduce="amax", include_self=True)
                zb, db = zb.view(b, cH, cW), db.view(b, cH, cW)
                belegt = torch.isfinite(zb).to(torch.float32)[:, None]
                if c > 1:
                    belegt = F.interpolate(belegt, size=(cH * c, cW * c), mode="bilinear", align_corners=False)
                bedeckt |= belegt[:, 0, :H, :W] > 0.5
                iy = torch.arange(H, device=dev) // c
                ix = torch.arange(W, device=dev) // c
                zL = zb[:, iy][:, :, ix]
                besser = zL < zbest
                zbest = torch.where(besser, zL, zbest)
                dbest = torch.where(besser, db[:, iy][:, :, ix], dbest)
                del sel, ci, cj, idx, zp, zb, gew, db, belegt, zL, besser
            # einzelne Lücken schließen (3×3-Closing)
            m = bedeckt.to(torch.float32)[:, None]
            m = -F.max_pool2d(-F.max_pool2d(m, 3, 1, 1), 3, 1, 1)
            geschlossen = m[:, 0] > 0.5
            luecke = geschlossen & ~torch.isfinite(zbest)
            if bool(luecke.any()):                                  # Detail am Rand aus der Nachbarschaft
                dbest = torch.where(luecke, F.max_pool2d(dbest[:, None], 9, 1, 4)[:, 0], dbest)
            dbest = torch.where(geschlossen, dbest, torch.zeros_like(dbest))
            original[s:e] = geschlossen.cpu().numpy()
            detail[s:e] = dbest.clamp(0, 1).to(torch.float16).cpu().numpy()
            del z, ok, zs, u, v, okx, oky, flaeche, spanne, stufe, det, innen, zbest, dbest, bedeckt, m, geschlossen, luecke
    return original, detail


def anteile(original, detail):
    """Pro Frame: Anteil der Bildfläche aus dem Original und mittlerer Detailanteil dort."""
    T = original.shape[0]
    o = original.reshape(T, -1)
    n = o.sum(1)
    dsum = (detail.reshape(T, -1).astype(np.float32) * o).sum(1)
    return (n / o.shape[1]).astype(np.float32), (dsum / np.maximum(n, 1)).astype(np.float32)


def toenen(bilder_u8, original, *, staerke_original=STAERKE_ORIGINAL, staerke_generiert=STAERKE_GENERIERT,
           balken=True, device=None, batch=16):
    """Bilder [T,H,W,3] uint8 einfärben: orange wo original (bool oder 0…1), sonst blau.
    Unten ein Balken: orange Teil = Original-Anteil des Frames."""
    import torch
    import torch.nn.functional as F

    dev = _geraet(device)
    T, H, W, _ = bilder_u8.shape
    out = np.empty_like(bilder_u8)
    co = torch.tensor(_farbe01(FARBE_ORIGINAL), device=dev).view(1, 3, 1, 1)
    cg = torch.tensor(_farbe01(FARBE_GENERIERT), device=dev).view(1, 3, 1, 1)
    bh = max(4, H // 80)
    with torch.no_grad():
        for s in range(0, T, batch):
            e = min(T, s + batch)
            img = torch.from_numpy(np.ascontiguousarray(bilder_u8[s:e])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            m = torch.from_numpy(np.ascontiguousarray(original[s:e], dtype=np.float32)).to(dev)[:, None]
            if m.shape[-2:] != img.shape[-2:]:
                m = F.interpolate(m, size=img.shape[-2:], mode="bilinear", align_corners=False)
            anteil = m.mean(dim=(1, 2, 3)).cpu().numpy()
            m = F.avg_pool2d(m, 3, 1, 1, count_include_pad=False)          # weiche Kanten
            a = m * staerke_original + (1 - m) * staerke_generiert
            res = img * (1 - a) + (m * co + (1 - m) * cg) * a
            if balken:
                for i, p in enumerate(anteil):
                    x = int(round(float(p) * W))
                    res[i, :, H - bh:, :x] = co[0]
                    res[i, :, H - bh:, x:] = cg[0]
            out[s:e] = (res.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return out


def video_schreiben(bilder_u8, pfad, fps=16) -> str:
    """[T,H,W,3] uint8 als mp4 (wie Lyra über easy_io/imageio, sonst OpenCV)."""
    pfad = str(pfad)
    os.makedirs(os.path.dirname(pfad) or ".", exist_ok=True)
    bilder_u8 = np.ascontiguousarray(bilder_u8)
    fehler = []
    try:
        from lyra_2._ext.imaginaire.utils.easy_io import easy_io

        easy_io.dump(bilder_u8, pfad, file_format="mp4", format="mp4", fps=int(fps))
        return pfad
    except Exception as exc:
        fehler.append(f"easy_io: {exc!r}")
    try:
        import imageio.v2 as iio

        iio.mimsave(pfad, list(bilder_u8), fps=fps, macro_block_size=1, quality=7)
        return pfad
    except Exception as exc:
        fehler.append(f"imageio: {exc!r}")
    import cv2

    h, w = bilder_u8.shape[1:3]
    wr = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not wr.isOpened():
        raise RuntimeError(f"Video konnte nicht geschrieben werden: {pfad} ({'; '.join(fehler)})")
    for f in bilder_u8:
        wr.write(np.ascontiguousarray(f[..., ::-1]))
    wr.release()
    return pfad


def diagramm(pfad, anteil, detail_mittel, original_frames=(), teile=None, titel="") -> str | None:
    """Anteil der Bildfläche aus dem Original pro Frame (und wie viel davon detailtreu ist)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    ink, ink2, gitter = "#1f1f1f", "#5c5c5c", "#e4e4e4"
    org = "#%02X%02X%02X" % FARBE_ORIGINAL
    T = len(anteil)
    x = np.arange(T)
    y1 = 100 * np.asarray(anteil, dtype=np.float64)
    y2 = 100 * np.asarray(anteil, dtype=np.float64) * np.asarray(detail_mittel, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8.0, 3.4), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(x, y1, color=org, lw=2.0, solid_capstyle="round", label="Bildfläche aus dem Original")
    ax.plot(x, y2, color=org, lw=1.6, ls=(0, (4, 2.5)), label="davon mit den Details des Originals")
    for f in original_frames:
        ax.axvline(f, color=ink2, lw=0.8, ls=":", zorder=0)
    if original_frames:
        ax.text(original_frames[0], 103, "Originalbild", color=ink2, fontsize=8, ha="center", va="bottom")
    if teile is not None:
        teile = list(teile)
        for name in dict.fromkeys(teile):
            idx = [i for i, t in enumerate(teile) if t == name]
            mitte = (idx[0] + idx[-1]) / 2
            text = {"zoom_out": "Zoom-out (rückwärts abgespielt)", "zoom_in": "Zoom-in"}.get(name, name)
            ax.text(mitte, -16, text, color=ink2, fontsize=8, ha="center", va="top")
    if T > 1:
        ax.annotate(f"{y1[-1]:.0f} %", (x[-1], y1[-1]), xytext=(4, 0), textcoords="offset points",
                    color=ink, fontsize=8, va="center")
        ax.annotate(f"{y2[-1]:.0f} %", (x[-1], y2[-1]), xytext=(4, 0), textcoords="offset points",
                    color=ink2, fontsize=8, va="center")
    ax.set_xlim(0, max(T - 1, 1))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels([f"{v} %" for v in (0, 25, 50, 75, 100)])
    ax.set_xlabel("Frame", color=ink2, fontsize=9)
    ax.grid(axis="y", color=gitter, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=ink2, labelsize=8)
    leg = ax.legend(loc="lower left", fontsize=8, frameon=False)
    for t in leg.get_texts():
        t.set_color(ink)
    if titel:
        ax.set_title(titel, color=ink, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(pfad)
    plt.close(fig)
    return pfad


def frames_speichern(stamm, original, detail, bilder_u8, *, original_frames, quelle, fps=16, teile=None, titel=""):
    """Masken, Tabelle, Diagramm und Video unter <stamm>.npz/.csv/.png/.mp4 speichern."""
    os.makedirs(os.path.dirname(stamm) or ".", exist_ok=True)
    T, H, W = original.shape
    anteil, dm = anteile(original, detail)
    np.savez_compressed(
        stamm + ".npz",
        original_bits=np.packbits(original, axis=-1),
        form=np.asarray([T, H, W], dtype=np.int64),
        detail_halb=np.round(detail[:, ::2, ::2].astype(np.float32) * 255).astype(np.uint8),
        anteil_original=anteil,
        detail_mittel=dm,
        original_frames=np.asarray(list(original_frames), dtype=np.int64),
        teile=np.asarray(teile if teile is not None else [quelle] * T),
        quelle=np.asarray(quelle),
        farbe_original=np.asarray(FARBE_ORIGINAL, dtype=np.uint8),
        farbe_generiert=np.asarray(FARBE_GENERIERT, dtype=np.uint8),
    )
    with open(stamm + ".csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame"] + (["teil"] if teile is not None else []) + ["anteil_original", "detailanteil_original"])
        for i in range(T):
            w.writerow([i] + ([teile[i]] if teile is not None else []) + [f"{anteil[i]:.4f}", f"{dm[i]:.4f}"])
    try:
        diagramm(stamm + ".png", anteil, dm, original_frames, teile, titel)
    except Exception as exc:
        say(f"Diagramm übersprungen: {exc!r}")
    getoent = toenen(bilder_u8, original)
    video_schreiben(np.concatenate([getoent, bilder_u8], axis=1), stamm + ".mp4", fps=fps)
    return anteil, dm


def lade_frame_herkunft(npz_pfad):
    """Masken wieder einlesen: original [T,H,W] bool, detail [T,H/2,W/2] float32, Inhalt als dict."""
    d = dict(np.load(npz_pfad, allow_pickle=False))
    T, H, W = (int(x) for x in d["form"])
    original = np.unpackbits(d["original_bits"], axis=-1, count=W).astype(bool)
    return original, d["detail_halb"].astype(np.float32) / 255.0, d


# ---- Anbindung an Lyra (aufgerufen von lyra2_launch.py) ------------------------------------------
def kameras_aus_batch(data_batch) -> dict:
    """Vor der Generierung: Tiefe des Originals und alle Kameras der Fahrt (Kopie auf der CPU)."""
    d = data_batch["depth"][0, 0]
    while d.dim() > 2:
        d = d[0]
    return {
        "depth0": d.detach().float().cpu().numpy(),
        "w2cs": data_batch["camera_w2c"][0].detach().float().cpu().numpy(),
        "Ks": data_batch["intrinsics"][0].detach().float().cpu().numpy(),
    }


class Sammler:
    """Lyras Zoom erzeugt erst zoom_in, dann zoom_out – das Gesamtvideo entsteht, wenn beide da sind."""

    def __init__(self):
        self.offen: dict[str, dict] = {}


def nach_generierung(res, kam, args, prefix, sammler) -> None:
    """Nach run_lyra2_sample: Herkunft für alle Frames berechnen und neben Lyras Videos speichern."""
    import torch

    vid = res["video"][0].float().clamp(-1, 1)                              # [C,T,H,W]
    T = min(int(vid.shape[1]), int(kam["w2cs"].shape[0]))
    bilder = ((vid[:, :T] + 1) * 127.5 + 0.5).clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    H, W = bilder.shape[1:3]
    if tuple(kam["depth0"].shape) != (H, W):
        raise ValueError(f"Tiefe {kam['depth0'].shape} passt nicht zum Video {H}x{W}")
    t0 = time.time()
    rechnen = dict(depth0=kam["depth0"], K0=kam["Ks"][0], w2c0=kam["w2cs"][0], w2cs=kam["w2cs"][:T], Ks=kam["Ks"][:T])
    try:
        original, detail = frame_herkunft(**rechnen)
    except RuntimeError as exc:                                              # z. B. GPU-Speicher voll
        if "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        say("GPU-Speicher knapp – rechne auf der CPU")
        original, detail = frame_herkunft(**rechnen, device="cpu")
    anteil, _ = anteile(original, detail)
    say(f"{prefix}: {T} Frames in {time.time() - t0:.0f} s – Original-Anteil erster Frame {anteil[0]:.0%}, "
        f"letzter {anteil[-1]:.0%}, Mittel {anteil.mean():.0%}")
    out = args.output_path
    fps = int(getattr(args, "fps", 16) or 16)
    for tag in ("zoom_in", "zoom_out"):
        if prefix.endswith("_" + tag):
            base = prefix[: -len(tag) - 1]
            stamm = os.path.join(out, base, f"{tag}_herkunft")
            frames_speichern(stamm, original, detail, bilder, original_frames=[0], quelle=tag, fps=fps,
                             titel=f"{base} – {tag}")
            say(f"gespeichert: {stamm}.mp4")
            teil = sammler.offen.setdefault(base, {})
            teil[tag] = (original, detail, bilder)
            if "zoom_in" in teil and "zoom_out" in teil:
                o_out, d_out, b_out = teil.pop("zoom_out")
                o_in, d_in, b_in = teil.pop("zoom_in")
                sammler.offen.pop(base, None)
                n_out = int(o_out.shape[0])
                teile = ["zoom_out"] * n_out + ["zoom_in"] * int(o_in.shape[0])
                stamm = os.path.join(out, "videos", f"{base}_herkunft")
                # wie Lyras Gesamtvideo: Zoom-out rückwärts, dann Zoom-in (Original bei n_out-1 und n_out)
                frames_speichern(stamm, np.concatenate([o_out[::-1], o_in]), np.concatenate([d_out[::-1], d_in]),
                                 np.concatenate([b_out[::-1], b_in]), original_frames=[n_out - 1, n_out],
                                 quelle="zoom", fps=fps, teile=teile, titel=base)
                say(f"Gesamtvideo gespeichert: {stamm}.mp4")
            return
    base = prefix[: -len("_custom_traj")] if prefix.endswith("_custom_traj") else prefix
    stamm = os.path.join(out, f"{base}_herkunft")
    frames_speichern(stamm, original, detail, bilder, original_frames=[0], quelle="traj", fps=fps, titel=base)
    say(f"gespeichert: {stamm}.mp4")


# =============================================================================
#  2) Gaussian Splats
# =============================================================================
def _da3_pfad() -> None:
    """depth_anything_3 liegt in Lyra unter lyra_2/_src/inference/depth_anything_3/src."""
    try:
        import lyra_2
    except ImportError:
        return
    p = Path(lyra_2.__file__).resolve().parent / "_src" / "inference" / "depth_anything_3" / "src"
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def kamera_eff(K, H, W):
    """Brennweiten und Bildmitte so, wie DA3/gsplat rendern (Bildmitte wird immer mittig gesetzt)."""
    K = np.asarray(K, dtype=np.float64)
    Kn = K.copy()
    Kn[..., 0, :] /= W
    Kn[..., 1, :] /= H
    Ki = np.linalg.inv(Kn)

    def strahl(p):
        r = np.einsum("...ij,j->...i", Ki, np.asarray(p, dtype=np.float64))
        return r / np.linalg.norm(r, axis=-1, keepdims=True)

    fov_x = np.arccos(np.clip((strahl([0, 0.5, 1]) * strahl([1, 0.5, 1])).sum(-1), -1, 1))
    fov_y = np.arccos(np.clip((strahl([0.5, 0, 1]) * strahl([0.5, 1, 1])).sum(-1), -1, 1))
    return W / (2 * np.tan(fov_x / 2)), H / (2 * np.tan(fov_y / 2)), W / 2.0, H / 2.0


def ply_laden(pfad):
    from plyfile import PlyData

    ply = PlyData.read(str(pfad))
    if "vertex" not in ply:
        raise ValueError(f"kein 'vertex'-Element in {pfad}")
    v = ply["vertex"].data
    namen = list(v.dtype.names or [])
    for n in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]:
        if n not in namen:
            raise ValueError(f"Eigenschaft '{n}' fehlt in {pfad}")
    return v


def ply_schreiben(pfad, v, *, extra: dict, f_dc=None, rest_faktor=None, auswahl=None) -> None:
    """Splats schreiben: alle Eigenschaften von v, f_dc ggf. ersetzt, dazu die Eigenschaften in extra (float32)."""
    from plyfile import PlyData, PlyElement

    namen = [n for n in v.dtype.names if n not in extra]
    descr = [(n, v.dtype[n].str) for n in namen] + [(n, "<f4") for n in extra]
    quelle = v if auswahl is None else v[auswahl]
    out = np.empty(len(quelle), dtype=descr)
    for n in namen:
        out[n] = quelle[n]
    if f_dc is not None:
        fd = f_dc if auswahl is None else f_dc[auswahl]
        for i in range(3):
            out[f"f_dc_{i}"] = fd[:, i]
    if rest_faktor is not None:
        rf = rest_faktor if auswahl is None else rest_faktor[auswahl]
        for n in namen:
            if n.startswith("f_rest_"):
                out[n] = out[n] * rf
    for n, wert in extra.items():
        out[n] = (wert if auswahl is None else wert[auswahl]).astype(np.float32)
    Path(pfad).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(out, "vertex")]).write(str(pfad))


def video_lesen(pfad, n_max=None, groesse=None):
    """Frames als [T,H,W,3] uint8 RGB (optional verkleinert auf groesse=(w, h))."""
    import cv2

    cap = cv2.VideoCapture(str(pfad))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video lässt sich nicht öffnen: {pfad}")
    bilder = []
    try:
        while n_max is None or len(bilder) < n_max:
            ok, f = cap.read()
            if not ok or f is None:
                break
            if groesse is not None:
                f = cv2.resize(f, groesse, interpolation=cv2.INTER_AREA)
            bilder.append(f[..., ::-1])
    finally:
        cap.release()
    if not bilder:
        raise RuntimeError(f"keine Frames in {pfad}")
    return np.ascontiguousarray(np.stack(bilder))


def video_groesse(pfad):
    import cv2

    cap = cv2.VideoCapture(str(pfad))
    try:
        if not cap.isOpened():
            return None
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (h, w) if h > 0 and w > 0 else None
    finally:
        cap.release()


def video_finden(rekon: Path) -> Path | None:
    """Das Video, aus dem rekonstruiert wurde: aus vipe_predictions.npz, sonst aus dem Ordnernamen."""
    vp = rekon / "vipe_predictions.npz"
    if vp.is_file():
        try:
            with np.load(vp, allow_pickle=False) as d:
                if "input_video_path" in d:
                    p = Path(str(d["input_video_path"].reshape(-1)[0]))
                    if p.is_file():
                        return p
        except Exception:
            pass
    name = rekon.name
    if "_gs_" in name:
        p = rekon.parent / (name[: name.rfind("_gs_")] + ".mp4")
        if p.is_file():
            return p
    return None


def eingabebild_suchen(video: Path) -> Path | None:
    """Kopie des Eingabebildes im Lauf-Ordner (input_<Bild>), bis zu drei Ebenen über dem Video."""
    d = video.parent
    for _ in range(3):
        treffer = sorted(p for p in d.glob("input_*") if p.suffix in BILDENDUNGEN)
        if treffer:
            return treffer[0]
        d = d.parent
    return None


def aehnlichste_frames(video: Path, bild: Path) -> list[int]:
    """Frames, die dem Eingabebild am meisten gleichen (beim Zoom zwei identische)."""
    import cv2

    ref = cv2.imread(str(bild), cv2.IMREAD_COLOR)
    if ref is None:
        return []
    hw = video_groesse(video)
    if hw is None:
        return []
    w = 64
    h = max(8, int(round(w * hw[0] / hw[1])))
    ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32)
    kl = video_lesen(video, groesse=(w, h)).astype(np.float32)
    mse = ((kl - ref[None]) ** 2).mean(axis=(1, 2, 3))
    best = int(np.argmin(mse))
    sel = [best] + [n for n in (best - 1, best + 1)
                    if 0 <= n < len(mse) and mse[n] <= 1.25 * mse[best] + 2.0]
    return sorted(sel)


def original_frames_finden(video: Path | None, angabe: str | None):
    """Rückgabe: Frame-Nummern des Originalbildes, woher sie stammen, Teile (zoom_out/zoom_in) oder None."""
    teile = None
    npz = video.with_name(video.stem + "_herkunft.npz") if video is not None else None
    if npz is not None and npz.is_file():
        with np.load(npz, allow_pickle=False) as d:
            if "teile" in d and len(set(d["teile"].tolist())) > 1:
                teile = [str(t) for t in d["teile"]]
            if not angabe and "original_frames" in d:
                return [int(x) for x in d["original_frames"]], f"aus {npz.name}", teile
    if angabe:
        return [int(x) for x in angabe.replace(" ", "").split(",") if x != ""], "angegeben", teile
    if video is not None:
        bild = eingabebild_suchen(video)
        if bild is not None:
            idx = aehnlichste_frames(video, bild)
            if idx:
                return idx, f"am ähnlichsten zu {bild.name}", teile
    return [0], "Standard (Frame 0) – mit --original-frames angeben, falls das nicht stimmt", teile


class Szene:
    """Splats auf der GPU; rendert wie Lyras Rekonstruktion (gsplat über DA3) oder – ohne gsplat –
    als einfache Punktwolke (nur als Notlösung und zum Testen)."""

    def __init__(self, means, scales, rots, opac, geraet, renderer="auto"):
        import torch

        self.torch = torch
        self.dev = geraet
        self.M = int(len(means))
        self.means = torch.from_numpy(np.ascontiguousarray(means, dtype=np.float32)).to(geraet)
        self.methode = "punkte"
        self._gs_geprueft = False
        if renderer == "gsplat" or (renderer == "auto" and geraet.type == "cuda"):
            try:
                _da3_pfad()
                import gsplat  # noqa: F401  (prüft nur, ob es da ist)
                from depth_anything_3.model.utils.gs_renderer import render_3dgs
                from depth_anything_3.specs import Gaussians

                self._G, self._render3dgs = Gaussians, render_3dgs
                t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(geraet)[None]  # noqa: E731
                self._basis = dict(means=self.means[None], scales=t(scales), rotations=t(rots), opacities=t(opac))
                self.methode = "gsplat"
            except Exception as exc:
                say(f"gsplat/DA3-Renderer nicht verfügbar ({exc!r}) – nehme eine einfache Punkt-Näherung")

    def render(self, w2c, K, H, W, farben=None, chunk=1):
        """w2c [V,4,4], K [V,3,3] (numpy); farben [M,3] in 0…1 (torch) oder None.
        Rückgabe: rgb [V,3,H,W], tiefe [V,H,W] (0 = dort ist nichts) – beides torch auf dem Gerät."""
        w2c = np.asarray(w2c, dtype=np.float32).reshape(-1, 4, 4)
        K = np.asarray(K, dtype=np.float32).reshape(-1, 3, 3)
        if self.methode == "gsplat":
            try:
                out = self._gsplat(w2c, K, H, W, farben, chunk)
                self._gs_geprueft = True
                return out
            except Exception as exc:
                if self._gs_geprueft:            # lief schon einmal – dann ist es ein echter Fehler (z. B. Speicher)
                    raise
                say(f"Rendern mit gsplat fehlgeschlagen ({exc!r}) – nehme die Punkt-Näherung")
                import traceback

                traceback.print_exc()
                self.methode = "punkte"
        return self._punkte(w2c, K, H, W, farben)

    def _gsplat(self, w2c, K, H, W, farben, chunk):
        """Wie Lyras Rekonstruktion: render_3dgs aus DA3 (gsplat), Farbe nur über die Grundfarbe (f_dc)."""
        torch = self.torch
        if farben is None:
            harm = torch.zeros((1, self.M, 3, 1), device=self.dev)
        else:
            harm = ((farben.to(self.dev, torch.float32) - 0.5) / SH_C0)[None, :, :, None]
        g = self._G(harmonics=harm, **self._basis)
        Kn = torch.from_numpy(K.copy()).to(self.dev)
        Kn[:, 0, :] /= W
        Kn[:, 1, :] /= H
        E = torch.from_numpy(w2c).to(self.dev)
        rgbs, tiefen = [], []
        with torch.no_grad():
            for s in range(0, len(E), chunk):
                rgb, d = self._render3dgs(extrinsics=E[s:s + chunk], intrinsics=Kn[s:s + chunk], image_shape=(H, W),
                                          gaussian=g, num_view=int(E[s:s + chunk].shape[0]),
                                          use_sh=True, color_mode="RGB+ED")
                rgbs.append(rgb.float())
                tiefen.append(d.float())
        return torch.cat(rgbs), torch.nan_to_num(torch.cat(tiefen), nan=0.0)

    def _punkte(self, w2c, K, H, W, farben):
        """Notlösung: Mittelpunkte projizieren, der vorderste gewinnt, Lücken aus den Nachbarn füllen."""
        torch = self.torch
        import torch.nn.functional as F

        fx, fy, cx, cy = kamera_eff(K, H, W)
        rgbs, tiefen = [], []
        if farben is None:
            farben = torch.full((self.M, 3), 0.5, device=self.dev)
        farben = farben.to(self.dev, torch.float32)
        for i in range(len(w2c)):
            R = torch.from_numpy(w2c[i, :3, :3]).to(self.dev)
            t = torch.from_numpy(w2c[i, :3, 3]).to(self.dev)
            Xc = self.means @ R.T + t
            z = Xc[:, 2]
            zs = torch.where(z > 1e-6, z, torch.ones_like(z))
            u = float(fx[i]) * Xc[:, 0] / zs + cx
            v = float(fy[i]) * Xc[:, 1] / zs + cy
            ok = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            idx = v[ok].long() * W + u[ok].long()
            zz = z[ok]
            zb = torch.full((H * W,), float("inf"), device=self.dev)
            zb.scatter_reduce_(0, idx, zz, reduce="amin", include_self=True)
            gew = zz <= zb[idx]
            col = torch.zeros((H * W, 3), device=self.dev)
            col[idx[gew]] = farben[ok][gew]
            zb = zb.view(1, 1, H, W)
            da = torch.isfinite(zb).float()
            col = col.T.reshape(1, 3, H, W) * da
            for _ in range(3):                                   # Lücken füllen
                zmin = -F.max_pool2d(-torch.where(da > 0, zb, torch.full_like(zb, 1e30)), 3, 1, 1)
                nsum = F.avg_pool2d(da, 3, 1, 1) * 9
                csum = F.avg_pool2d(col, 3, 1, 1) * 9
                leer = (da == 0) & (nsum > 0)
                zb = torch.where(leer, zmin, zb)
                col = torch.where(leer, csum / nsum.clamp(min=1), col)
                da = torch.where(leer, torch.ones_like(da), da)
            rgbs.append(col[0])
            tiefen.append(torch.where(da[0, 0] > 0, zb[0, 0], torch.zeros_like(zb[0, 0])))
        return torch.stack(rgbs), torch.stack(tiefen)

    def projizieren(self, w2c, fx, fy, cx, cy, H, W, idx=None):
        """Mittelpunkte in eine Kamera: (u, v, z, im_bild) – für alle oder die Splats idx."""
        torch = self.torch
        X = self.means if idx is None else self.means[idx]
        R = torch.from_numpy(np.asarray(w2c[:3, :3], dtype=np.float32)).to(self.dev)
        t = torch.from_numpy(np.asarray(w2c[:3, 3], dtype=np.float32)).to(self.dev)
        Xc = X @ R.T + t
        z = Xc[:, 2]
        zs = torch.where(z > 1e-6, z, torch.ones_like(z))
        u = float(fx) * Xc[:, 0] / zs + float(cx)
        v = float(fy) * Xc[:, 1] / zs + float(cy)
        im_bild = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        return u, v, z, im_bild

    def sichtbar(self, w2c, K, H, W, tiefe, toleranz, idx=None, block=4_000_000):
        """Ist der Splat aus dieser Kamera zu sehen? Tiefentest gegen die gerenderte Tiefe [H,W].
        Rückgabe: sichtbar (bool), z (Tiefe in dieser Kamera), verhaeltnis z / sichtbare Tiefe
        (0 = dort ist sonst nichts, inf = außerhalb des Bildes) – sichtbar heißt verhaeltnis <= 1 + toleranz."""
        torch = self.torch
        fx, fy, cx, cy = (float(np.asarray(a).reshape(-1)[0]) for a in kamera_eff(K, H, W))
        n = self.M if idx is None else int(idx.numel())
        zall = torch.zeros(n, dtype=torch.float32, device=self.dev)
        verh = torch.full((n,), float("inf"), dtype=torch.float32, device=self.dev)
        for s in range(0, n, block):
            e = min(n, s + block)
            sub = torch.arange(s, e, device=self.dev) if idx is None else idx[s:e]
            u, v, z, im_bild = self.projizieren(w2c, fx, fy, cx, cy, H, W, sub)
            iu = u.clamp(0, W - 1).long()
            iv = v.clamp(0, H - 1).long()
            D = tiefe[iv, iu]
            r = torch.where(D > 0, z / D.clamp(min=1e-12), torch.zeros_like(z))
            verh[s:e] = torch.where(im_bild, r, torch.full_like(r, float("inf")))
            zall[s:e] = z
        return verh <= 1.0 + toleranz, zall, verh


def splats_auswerten(a) -> dict:
    import torch

    t_start = time.time()
    rekon = Path(a.rekon).expanduser().resolve()
    ply_pfad = Path(a.ply).expanduser().resolve() if a.ply else rekon / "reconstructed_scene.ply"
    kam_pfad = rekon / "cameras.npz"
    for p in (ply_pfad, kam_pfad):
        if not p.is_file():
            raise FileNotFoundError(f"nicht gefunden: {p}")
    ausgabe = Path(a.ausgabe).expanduser().resolve() if a.ausgabe else rekon / "herkunft"
    ausgabe.mkdir(parents=True, exist_ok=True)

    with np.load(kam_pfad, allow_pickle=False) as kd:
        kam = {k: kd[k] for k in kd.files}
    w2c = np.asarray(kam["w2c_render"], dtype=np.float32)
    if w2c.shape[-2:] == (3, 4):
        w2c = np.concatenate([w2c, np.tile(np.array([[[0, 0, 0, 1]]], np.float32), (len(w2c), 1, 1))], axis=1)
    for key in ("intrinsics_render", "intrinsics_vipe"):
        if key in kam:
            K = np.asarray(kam[key], dtype=np.float32)
            break
    else:
        raise KeyError(f"keine Kamera-Intrinsik (intrinsics_render/intrinsics_vipe) in {kam_pfad}")
    N = int(len(w2c))
    if K.ndim == 2:
        K = np.repeat(K[None], N, axis=0)

    video = Path(a.video).expanduser().resolve() if a.video else video_finden(rekon)
    if video is not None and not video.is_file():
        raise FileNotFoundError(f"Video nicht gefunden: {video}")
    hw = video_groesse(video) if video is not None else None
    if hw is None and (rekon / "gs_trajectory.mp4").is_file():
        hw = video_groesse(rekon / "gs_trajectory.mp4")
    if hw is None:
        hw = (int(round(2 * K[0, 1, 2])), int(round(2 * K[0, 0, 2])))
    H, W = hw
    orig_frames, wie, teile = original_frames_finden(video, a.original_frames)
    orig_frames = [f for f in orig_frames if 0 <= f < N]
    if not orig_frames:
        raise ValueError(f"keine gültigen Original-Frames (Szene hat {N} Kameras)")
    say(f"Szene: {ply_pfad}")
    say(f"Video: {video if video else '(unbekannt)'} | {N} Kameras, {W}x{H}")
    say(f"Original-Frame(s): {orig_frames} ({wie})")

    v = ply_laden(ply_pfad)
    M = int(len(v))
    means = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    f_dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32)
    with np.errstate(over="ignore"):
        opac = (1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))).astype(np.float32)
        scales = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float32))
    rots = np.stack([v[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)
    dev = _geraet(a.geraet)
    szene = Szene(means, scales, rots, opac, dev, renderer=a.renderer)
    say(f"{_zahl(M)} Splats, Renderer: {szene.methode} auf {dev}")
    del scales, rots

    # ---- Herkunft: aus einer der Original-Kameras sichtbar? ---------------------------------------------
    orig = torch.zeros(M, dtype=torch.bool, device=dev)
    z_ref = torch.zeros(M, dtype=torch.float32, device=dev)
    f_ref = torch.ones(M, dtype=torch.float32, device=dev)
    verh_min = torch.full((M,), float("inf"), dtype=torch.float32, device=dev)
    fx_all = kamera_eff(K, H, W)[0]
    for k in orig_frames:
        _, tiefe = szene.render(w2c[k:k + 1], K[k:k + 1], H, W)
        vis, z, verh = szene.sichtbar(w2c[k], K[k:k + 1], H, W, tiefe[0], a.toleranz)
        neu = vis & ~orig
        z_ref[neu] = z[neu]
        f_ref[neu] = float(fx_all[k])
        orig |= vis
        verh_min = torch.minimum(verh_min, verh)
        del tiefe, vis, z, neu, verh
    n_orig = int(orig.sum())
    say(f"aus dem Original: {_zahl(n_orig)} von {_zahl(M)} Splats ({n_orig / max(M, 1):.1%})")
    # wie stark hängt das Ergebnis vom Spielraum ab?
    empfindlichkeit = {f"{t:.2f}": round(float((verh_min <= 1.0 + t).float().mean()), 4)
                       for t in sorted({0.02, 0.04, a.toleranz, 0.10, 0.15})}
    say("Anteil Original je nach --toleranz: " + ", ".join(f"{t}: {v:.1%}" for t, v in empfindlichkeit.items()))
    del verh_min

    # ---- Detailanteil: wie nah ist die Kamera diesen Stellen später gekommen? -----------------------------
    detail = torch.zeros(M, dtype=torch.float32, device=dev)
    idx_o = torch.nonzero(orig).flatten()
    if a.detail_schritt > 0 and n_orig > 0:
        m_max = torch.ones(n_orig, dtype=torch.float32, device=dev)
        frames = sorted(set(range(0, N, a.detail_schritt)) | set(orig_frames))
        zr, fr = z_ref[idx_o], f_ref[idx_o]
        for s in range(0, len(frames), 4):
            gruppe = frames[s:s + 4]
            _, tiefen = szene.render(w2c[gruppe], K[gruppe], H, W)
            for j, t in enumerate(gruppe):
                vis, z, _ = szene.sichtbar(w2c[t], K[t:t + 1], H, W, tiefen[j], a.toleranz, idx=idx_o)
                m = (float(fx_all[t]) / z.clamp(min=1e-6)) / (fr / zr.clamp(min=1e-6))
                m_max = torch.maximum(m_max, torch.where(vis, m, torch.zeros_like(m)))
            del tiefen
        detail[idx_o] = (1.0 / (m_max * m_max)).clamp(0, 1)
        say(f"Detailanteil der Original-Splats: Mittel {float(detail[idx_o].mean()):.2f} "
            f"(1 = nie näher gesehen als im Original), aus {len(frames)} Kameras")
    elif n_orig > 0:
        detail[idx_o] = 1.0

    # ---- Einfärben und speichern ----------------------------------------------------------------------
    co = torch.tensor(_farbe01(FARBE_ORIGINAL), device=dev)
    cg = torch.tensor(_farbe01(FARBE_GENERIERT), device=dev)
    w = orig.float() if a.farbe == "binaer" else detail                     # 1 = orange, 0 = blau
    staerke = (w * a.staerke_original + (1 - w) * a.staerke_generiert)[:, None]
    zielfarbe = w[:, None] * co + (1 - w[:, None]) * cg
    rgb = 0.5 + SH_C0 * torch.from_numpy(f_dc).to(dev)
    rgb_t = (1 - staerke) * rgb + staerke * zielfarbe
    f_dc_t = ((rgb_t - 0.5) / SH_C0).cpu().numpy().astype(np.float32)
    rest_faktor = (1 - staerke[:, 0]).cpu().numpy().astype(np.float32)
    herkunft_np = orig.cpu().numpy()
    extra = {"herkunft": herkunft_np.astype(np.float32), "detail": detail.cpu().numpy()}
    dateien = {}
    ziel = ausgabe / f"{ply_pfad.stem}_herkunft.ply"
    ply_schreiben(ziel, v, extra=extra, f_dc=f_dc_t, rest_faktor=rest_faktor)
    dateien["ply_eingefaerbt"] = str(ziel)
    say(f"gespeichert: {ziel}")
    if a.teilen:
        for name, sel in (("nur_original", herkunft_np), ("nur_generiert", ~herkunft_np)):
            ziel = ausgabe / f"{ply_pfad.stem}_{name}.ply"
            ply_schreiben(ziel, v, extra=extra, auswahl=sel)
            dateien[f"ply_{name}"] = str(ziel)
            say(f"gespeichert: {ziel} ({_zahl(sel.sum())} Splats)")

    statistik = {
        "szene": str(ply_pfad),
        "kameras": str(kam_pfad),
        "video": str(video) if video else None,
        "bildgroesse": [W, H],
        "kameras_anzahl": N,
        "original_frames": orig_frames,
        "original_frames_bestimmt": wie,
        "renderer": szene.methode,
        "splats": M,
        "splats_original": n_orig,
        "splats_generiert": M - n_orig,
        "anteil_original": round(n_orig / max(M, 1), 4),
        "detailanteil_original_mittel": round(float(detail[idx_o].mean()), 4) if n_orig else None,
        "toleranz": a.toleranz,
        "anteil_original_je_toleranz": empfindlichkeit,
        "detail_schritt": a.detail_schritt,
        "farbmodus": a.farbe,
        "farben": {"original": "#%02X%02X%02X" % FARBE_ORIGINAL, "generiert": "#%02X%02X%02X" % FARBE_GENERIERT},
        "staerke": {"original": a.staerke_original, "generiert": a.staerke_generiert},
    }

    # ---- Videos: eingefärbte Szene und das generierte Video mit 3D-Herkunft ---------------------------------
    fps = 16.0
    if "render_fps" in kam:
        fps = float(np.asarray(kam["render_fps"]).reshape(-1)[0])
    elif "fps" in kam:
        fps = float(np.asarray(kam["fps"]).reshape(-1)[0])
    fps = max(1.0, round(fps))
    if not a.kein_video:
        if szene.methode != "gsplat":
            say("Hinweis: ohne gsplat sind die Videos nur eine grobe Punkt-Darstellung")
        farben_t = ((torch.from_numpy(f_dc_t).to(dev) * SH_C0) + 0.5).clamp(0, 1)
        etikett = torch.stack([orig.float(), torch.ones_like(detail), detail], 1)   # R = Herkunft, G = Deckkraft
        getoent = np.empty((N, H, W, 3), np.uint8)
        anteil_3d = np.zeros(N, np.float32)
        detail_3d = np.zeros(N, np.float32)
        karten = np.zeros((N, H, W), np.float16)
        for s in range(0, N, 8):
            e = min(N, s + 8)
            rgb, _ = szene.render(w2c[s:e], K[s:e], H, W, farben=farben_t)
            getoent[s:e] = (rgb.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            lab, _ = szene.render(w2c[s:e], K[s:e], H, W, farben=etikett)
            deck = lab[:, 1]
            karte = torch.where(deck > 0.05, lab[:, 0] / deck.clamp(min=1e-6), torch.zeros_like(deck)).clamp(0, 1)
            dk = torch.where(deck > 0.05, lab[:, 2] / deck.clamp(min=1e-6), torch.zeros_like(deck)).clamp(0, 1)
            karten[s:e] = karte.to(torch.float16).cpu().numpy()
            anteil_3d[s:e] = (karte > 0.5).float().mean(dim=(1, 2)).cpu().numpy()
            o = (karte > 0.5).float()
            detail_3d[s:e] = ((dk * o).sum(dim=(1, 2)) / o.sum(dim=(1, 2)).clamp(min=1)).cpu().numpy()
            del rgb, lab, deck, karte, dk, o
        normal = None
        gst = rekon / "gs_trajectory.mp4"
        if gst.is_file():
            try:
                normal = video_lesen(gst, n_max=N)
                if normal.shape != getoent.shape:
                    normal = None
            except Exception:
                normal = None
        if normal is None:
            normal = np.empty_like(getoent)
            farben_n = (0.5 + SH_C0 * torch.from_numpy(f_dc).to(dev)).clamp(0, 1)
            for s in range(0, N, 8):
                e = min(N, s + 8)
                rgb, _ = szene.render(w2c[s:e], K[s:e], H, W, farben=farben_n)
                normal[s:e] = (rgb.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            del farben_n, rgb
        ziel = ausgabe / "gs_trajectory_herkunft.mp4"
        video_schreiben(np.concatenate([getoent, normal], axis=1), ziel, fps=fps)
        dateien["video_szene"] = str(ziel)
        say(f"gespeichert: {ziel}")
        del getoent, normal
        if video is not None:
            try:
                bilder = video_lesen(video, n_max=N)
                if bilder.shape[1:3] != (H, W):
                    raise ValueError(f"Video {bilder.shape[2]}x{bilder.shape[1]} passt nicht zu {W}x{H}")
                n = len(bilder)
                ziel = ausgabe / "video_herkunft_3d.mp4"
                video_schreiben(np.concatenate([toenen(bilder, karten[:n]), bilder], axis=1), ziel, fps=fps)
                dateien["video_3d"] = str(ziel)
                say(f"gespeichert: {ziel}")
                with open(ausgabe / "video_herkunft_3d.csv", "w", newline="", encoding="utf-8") as fh:
                    wr = csv.writer(fh)
                    wr.writerow(["frame", "anteil_original", "detailanteil_original"])
                    for i in range(n):
                        wr.writerow([i, f"{anteil_3d[i]:.4f}", f"{detail_3d[i]:.4f}"])
                dateien["tabelle_3d"] = str(ausgabe / "video_herkunft_3d.csv")
                try:
                    diagramm(str(ausgabe / "video_herkunft_3d.png"), anteil_3d[:n], detail_3d[:n], orig_frames,
                             teile[:n] if teile is not None and len(teile) >= n else None,
                             titel="Herkunft nach der 3D-Szene")
                    dateien["diagramm_3d"] = str(ausgabe / "video_herkunft_3d.png")
                except Exception as exc:
                    say(f"Diagramm übersprungen: {exc!r}")
                statistik["video_anteil_original_mittel"] = round(float(anteil_3d[:n].mean()), 4)
            except Exception as exc:
                say(f"video_herkunft_3d übersprungen: {exc!r}")
    statistik["dateien"] = dateien
    statistik["dauer_s"] = round(time.time() - t_start, 1)
    with open(ausgabe / "herkunft_splats.json", "w", encoding="utf-8") as fh:
        json.dump(statistik, fh, indent=2, ensure_ascii=False)
    say(f"fertig in {statistik['dauer_s']:.0f} s – {ausgabe}")
    return statistik


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="Herkunft der Gaussian Splats: aus dem Originalbild (orange) oder von Lyra erzeugt (blau).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Beispiel:\n  python lyra2_herkunft.py <Lauf>/videos/leo-kok_gs_ours --video <Lauf>/videos/leo-kok.mp4",
    )
    p.add_argument("rekon", help="Rekonstruktionsordner (mit reconstructed_scene.ply und cameras.npz)")
    p.add_argument("--video", default=None, help="Video, aus dem rekonstruiert wurde (Standard: wird gesucht)")
    p.add_argument("--ply", default=None, help="andere .ply statt reconstructed_scene.ply")
    p.add_argument("--original-frames", default=None,
                   help="Frame(s) des Originalbildes im Video, z. B. 80,81 (Standard: aus <Video>_herkunft.npz "
                        "oder per Bildvergleich mit input_<Bild> im Lauf-Ordner)")
    p.add_argument("--toleranz", type=float, default=0.06,
                   help="Spielraum beim Tiefentest: ein Splat bis 6 %% hinter der sichtbaren Fläche zählt noch als sichtbar")
    p.add_argument("--staerke-original", type=float, default=STAERKE_ORIGINAL, help="Einfärbung orange (0 … 1)")
    p.add_argument("--staerke-generiert", type=float, default=STAERKE_GENERIERT, help="Einfärbung blau (0 … 1)")
    p.add_argument("--farbe", choices=["binaer", "detail"], default="binaer",
                   help="binaer = orange/blau; detail = Original-Splats je nach Detailanteil von orange nach blau")
    p.add_argument("--detail-schritt", type=int, default=4,
                   help="für den Detailanteil jede n-te Kamera prüfen (0 = keinen Detailanteil berechnen)")
    p.add_argument("--teilen", action="store_true", help="zusätzlich nur_original.ply und nur_generiert.ply schreiben")
    p.add_argument("--kein-video", action="store_true", help="keine Videos rendern")
    p.add_argument("--ausgabe", default=None, help="Ausgabeordner (Standard: <Rekonstruktionsordner>/herkunft)")
    p.add_argument("--geraet", default="auto", help="auto | cuda | cpu")
    p.add_argument("--renderer", choices=["auto", "gsplat", "punkte"], default="auto",
                   help="auto = gsplat auf der GPU (wie Lyra), punkte = einfache Näherung ohne gsplat")
    a = p.parse_args(argv)
    for name in ("staerke_original", "staerke_generiert"):
        if not 0.0 <= getattr(a, name) <= 1.0:
            p.error(f"--{name.replace('_', '-')} muss zwischen 0 und 1 liegen")
    if a.toleranz < 0:
        p.error("--toleranz muss ≥ 0 sein")
    try:
        splats_auswerten(a)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"FEHLER: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
