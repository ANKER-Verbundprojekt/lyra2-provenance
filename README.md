# lyra2-provenance

**Marking what a generative model added: provenance coloring for 3D Gaussian Splatting scenes generated from a single image with NVIDIA Lyra 2.0**

<p align="center">
  <img src="media/leo-kok_provenance_preview.webp" width="640" alt="Camera flight into a 3D scene generated from Leo Kok's drawing of Barrack 56 in Westerbork. Regions covered by the original drawing are tinted orange, regions without basis in the drawing blue.">
  <br>
  <sub>3D scene generated with Lyra 2.0 from Leo Kok, <i>Barrack 56, Westerbork camp</i>, February 1944.<br>
  Orange: covered by the original image. Blue: not visible from the original camera, no basis in the image.</sub>
</p>

Lyra 2.0 turns a single image into a video and then into an explorable 3D Gaussian Splatting (3DGS) scene. Once the camera moves into such a scene, nothing shows where the image ends and the model's invention begins. `lyra2_herkunft.py` adds this information after the fact: it tests every splat for whether it is visible from the camera of the original image, tints it accordingly and stores the result as a property of each splat in the exported PLY file, so the marking stays with the scene.

This repository accompanies the paper

> Henning, T., Meinecke, C., & Freybe, K. (2026). *Name still missing* (in preparation).

It is part of the joint research project [ANKER](https://github.com/ANKER-Verbundprojekt), which studies the impact of generative AI on Holocaust Remembrance

> **Language:** the scripts, their options and their messages are in German. *Herkunft* = provenance, *Original* = covered by the input image, *generiert* = generated.

**Contents:**
[What the colors mean](#what-the-colors-mean) ·
[Examples](#examples) ·
[Context and responsible use](#context-and-responsible-use) ·
[How it works](#how-it-works) ·
[Usage](#usage) ·
[Example run](#example-run) ·
[Limitations](#limitations) ·
[Rights and licenses](#rights-and-licenses) ·
[Citation](#citation) ·
[Acknowledgements](#acknowledgements)

## What the colors mean

| Color | Meaning | 
|---|---|---|
| Orange `#E69F00` | The splat is visible from the camera of the original image: its center lies at most δ = 6 % behind the depth rendered from there. |
| Blue `#0072B2` | The splat is not visible from the original camera. The image provides no basis for it. | 

The two colors come from the Okabe–Ito palette and stay distinguishable for the most common forms of color vision deficiency. Splats are tinted, not repainted (25 % orange, 45 % blue), so the scene remains recognizable.

## Examples

All videos are also in [`media/`](media/).

### Leo Kok, *Work Barrack 56, Westerbork camp*, February 1944

The camera starts behind the viewpoint of the original drawing and moves into the barrack. The further it goes, the more of what it sees is blue.

<!-- Video: replace the next line with media/leo-kok_provenance.mp4 (drag the file into the GitHub editor) -->
[![The generated barrack scene with provenance coloring: near the original viewpoint mostly orange, further inside increasingly blue](media/leo-kok_provenance_poster.jpg)](media/leo-kok_provenance.mp4)

The same scene without marking:

<!-- Video: replace the next line with media/leo-kok_uncolored.mp4 -->
[![The same scene without coloring](media/leo-kok_uncolored_poster.jpg)](media/leo-kok_uncolored.mp4)

### Heinz Geiringer, *Crying Boy Bent Over Table*, 1944

Painted in hiding in Amsterdam. The scene seen from outside, then from inside the room.

<!-- Video: replace the next line with media/geiringer_provenance.mp4 -->
[![The scene generated from Geiringer's painting, the room in orange, its surroundings in blue](media/geiringer_provenance_poster.jpg)](media/geiringer_provenance.mp4)

### Failure case: turning the camera sideways

When the camera turns sideways, which only a custom trajectory allows, Lyra 2.0 treats the drawing as a picture on a wall and generates a modern gallery around it (uncolored video frames). For the results above we therefore use the zoom mode, which only moves into the image and back out.

<!-- Video: replace the next line with media/leo-kok_failure-gallery.mp4 -->
[![Leo Kok's drawing hanging as a picture in a generated modern gallery](media/leo-kok_failure-gallery_poster.jpg)](media/leo-kok_failure-gallery.mp4)

## Context and responsible use

Both works were made by young Jewish artists under Nazi persecution: Leo Kok (1923–1945) in the Westerbork transit camp, Heinz Geiringer (1926–1945) while hiding in Amsterdam. Neither of them could consent to this use of their work.

- The scenes are model outputs, not reconstructions of historical spaces.
- The coloring is meant to stay with the scene. If you build on the PLY files, please keep the `herkunft` property and do not show generated views without saying what they are.
- The videos in this repository document the method. They are not licensed for reuse (see [media/README.md](media/README.md)).

## How it works

1. **Frames, during generation** (`lyra2_launch.py --herkunft`). The original image is projected with its depth map into every camera pose of the path, using the same geometry Lyra uses to build its 3D memory. Wherever it lands, the frame shows content of the original; everything else was generated. 
2. **Splats, after the 3D reconstruction** (`lyra2_herkunft.py`). The scene is rendered from the camera of the original image with gsplat, as in Lyra's own reconstruction. A splat counts as *original* if its center lies at most `--toleranz` (default 0.06) behind the rendered depth. The script also reports the share of original splats for δ = 2, 4, 6, 10 and 15 %, so the dependence on δ is visible. For original splats it estimates the detail share from how close later cameras came.


**Output files**

| File | Content |
|---|---|
| *Next to the generated video* | |
| `<video>_herkunft.mp4` | top: tinted frames, bottom: the generated video; the bar shows the share from the original |
| `<video>_herkunft.csv`, `.png` | per frame: share of the image area from the original and its detail share |
| `<video>_herkunft.npz` | the masks |
| *In `<reconstruction>/herkunft/`* | |
| `reconstructed_scene_herkunft.ply` | tinted scene with the properties `herkunft` and `detail` |
| `gs_trajectory_herkunft.mp4` | camera path through the tinted scene, below it the normal rendering |
| `video_herkunft_3d.mp4`, `.csv`, `.png` | the generated video tinted by the splats (with occlusion), share per frame |
| `herkunft_splats.json` | counts, settings, share of original splats per tolerance |

## Usage

### Lyra's two camera modes

Lyra 2.0 generates the video along a camera path and offers two ways to set it. The scripts support both (`MODE=zoom` or `MODE=traj` in `lyra2_run.sbatch`), but the provenance analysis is just tested on zoom.

| Mode | Camera path | Used here |
|---|---|---|
| **Zoom** (default, `MODE=zoom`; Lyra's `lyra2_zoomgs_inference`) | Lyra's own path: into the image (zoom-in) and back out (zoom-out). Distances are multiples of the scene's center depth (`ZOOM_IN`, `ZOOM_OUT`), lengths 81, 161, 241 … frames. We added a travel direction parallel to the floor or towards a vanishing point (`ZOOM_BODEN`), so the camera does not drift towards the ceiling. | for all results above |
| **Custom trajectory** (`MODE=traj`; Lyra's `lyra2_custom_traj_inference`) | Any path, given as one camera pose per frame in a `trajectory.npz`. `make_trajectory.py` builds such paths from the building blocks `rein`, `zurueck`, `raus`, `schwenk`, `links` and `rechts` (in, back, out to the start, pan, left, right) and adds a sentence describing the motion to the prompt of each 80-frame chunk. | in experiments; turning the camera led to the failure case |


### Provenance for an existing Lyra 2.0 reconstruction

Requirements: the Lyra 2.0 environment (Python 3.10, PyTorch, gsplat and Lyra's Depth Anything 3 module), so that the scene is rendered exactly as in Lyra's reconstruction, plus `numpy`, `plyfile` and `opencv-python`; `matplotlib` for the diagrams. Without gsplat, `--renderer punkte` falls back to a coarse point approximation that is only meant for testing.

The reconstruction folder must contain `reconstructed_scene.ply` and `cameras.npz`, as written by Lyra's `vipe_da3_gs_recon` or `vipe_da3_chunked_gs_recon`.

```bash
source ~/lyra2/lyra2_env.sh          # activates the Lyra environment (cluster set-up below)
python ~/lyra2/lyra2_herkunft.py <run>/videos/leo-kok_gs_ours --video <run>/videos/leo-kok.mp4
```

| Option | Meaning |
|---|---|
| `--toleranz 0.06` | tolerance δ of the depth test |
| `--farbe binaer` / `detail` | orange/blue, or original splats shaded from orange to blue by their detail share |
| `--teilen` | also write one PLY with only the original and one with only the generated splats |
| `--original-frames 80,81` | frame(s) of the original image in the video, if they are not found automatically |
| `--staerke-original`, `--staerke-generiert` | tint strength, 0 … 1 |
| `--kein-video` | skip the videos |
| `--renderer`, `--geraet` | `auto`/`gsplat`/`punkte` and `auto`/`cuda`/`cpu` |

All options: `python lyra2_herkunft.py --help`.

### Full pipeline on a Slurm cluster

The shell scripts were written for the GPU cluster Capella at TU Dresden (ZIH): Slurm partition `capella`, project account `p_anker_lyra`, a workspace `lyra2` on the file system `cat`. On another cluster, change the `#SBATCH` lines (partition, account) and the workspace lookup in `lyra2_env.sh`.

The scripts expect each other in the same folder; cloning into `~/lyra2` matches their defaults.

```bash
git clone https://github.com/ANKER-Verbundprojekt/lyra2-provenance.git ~/lyra2
cd ~/lyra2

# once: workspace, Hugging Face token (after accepting the Lyra 2.0 model license
# on Hugging Face) and installation, which takes 1–3 GPU hours
ws_allocate --filesystem cat --name lyra2 --duration 30 --reminder 14 --mailaddress <your address>
echo "<token>" > ~/.hf_token && chmod 600 ~/.hf_token
sbatch lyra2_install.sbatch

# one image with the settings of the example run below;
# IMAGE and PROMPT_FILE without a path are looked up in <workspace>/experimente/<EXPERIMENT>/inputs/
EXPERIMENT=herkunft HERKUNFT=1 IMAGE=leo-kok.png PROMPT_FILE=leo-kok_zoom.txt \
  ZOOM_IN=1.5 ZOOM_IN_FRAMES=241 ZOOM_OUT=0.15 ZOOM_OUT_FRAMES=81 sbatch lyra2_run.sbatch

# a series of images, one job per image and prompt variant
bash lyra2_serie.sh            # help: bash lyra2_serie.sh hilfe
bash lyra2_serie.sh status
```

| Script | Purpose |
|---|---|
| `lyra2_herkunft.py` | provenance of frames and splats: the method of the paper |
| `lyra2_launch.py` | runs Lyra's inference scripts unchanged and adds provenance per frame (`--herkunft`), a zoom direction towards an image point (`--travel-point`), the memory video in trajectory mode and a custom negative prompt |
| `make_trajectory.py` | camera paths for Lyra; estimates the floor plane so that the zoom moves parallel to the floor instead of rising towards the ceiling |
| `lyra2_run.sbatch` | one complete run: video, 3D scene, provenance |
| `lyra2_serie.sh` | a series with one job per image and prompt variant; `status` and `nachholen` (resubmit failed runs) |
| `lyra2_recon.sbatch` | only the 3D reconstruction of an existing video |
| `lyra2_herkunft.sbatch` | only the provenance of an existing reconstruction |
| `lyra2_install.sbatch` | installs Lyra 2.0 following its INSTALL.md, with the version fixes listed in the script header |
| `lyra2_env.sh` | environment: workspace, caches, conda (load with `source`) |

Each script describes its settings in its header.

## Example run

[`examples/leo-kok/`](examples/leo-kok/) contains the prompt and the run log of the Leo Kok scene (job 4450143, workspace paths shortened):

- Lyra 2.0 commit `9fffc9a` (2026-07-20), mode `zoom`, quality `fast` (DMD), seed 1, LoRA weights 0 and 0
- zoom-in 1.5 × center depth in 241 frames, zoom-out 0.15 × center depth in 81 frames; the combined video has 322 frames (zoom-out reversed, then zoom-in)
- zoom direction parallel to the estimated floor, towards image point (414, 310)
- provenance with the default settings (δ = 6 %)
- one NVIDIA H100, 11 minutes in total: 9 for the video, 1 for the 3D reconstruction, under 1 for the provenance

GPU inference is not guaranteed to be bit-identical, so a repeated run with the same seed may differ slightly.

## Limitations

- **Orange is not original.** Even splats seen from the original viewpoint were generated: every 80-frame chunk passes through the video autoencoder, which loses or invents small details, and the depth is estimated.
- **Visibility, not causation.** The method checks what is visible from the original camera. It does not trace which input the diffusion transformer drew on for a given pixel.
- **The result depends on δ.** `herkunft_splats.json` lists the share of original splats for several tolerances.
- **Drawings are out of distribution.** Video generation and depth estimation are trained mostly on modern, photographic scenes. Drawings with little perspective and unusual lighting lead to more hallucination, especially when the camera turns (see the failure case).

## Rights and licenses

- **Code and examples** (`*.py`, `*.sh`, `*.sbatch`, `examples/`): MIT License, see [LICENSE](LICENSE).
- **Lyra 2.0 is not included.** Its source code is released under the Apache 2.0 License; the model weights are released under the NVIDIA Internal Scientific Research and Development Model License (internal scientific research and development, non-production use). Download them yourself from Hugging Face and check the license before use.
- **Videos and images** in `media/` are not covered by the MIT License; see [media/README.md](media/README.md).
- **The original artworks are not part of this repository.** For the works and their terms of use, please refer to the sources below.

Artworks:

- Leo Kok (1923–1945), *Barrack 56, Westerbork camp*, February 1944. Image source: [MEMORISE 3D Prisoner Artwork Explorer](https://memorise.sdu.dk/3d-prisoner-paintings/).
  <!-- TODO: holding institution of the drawing, if MEMORISE / Kamp Westerbork name one -->
- Heinz Geiringer (1926–1945), *Crying Boy Bent Over Table*, 1944, painted in hiding in Amsterdam. United States Holocaust Memorial Museum, courtesy of Eva Schloss ([USHMM Photo Archives](https://collections.ushmm.org/search/catalog/pa1174686)).
  <!-- TODO: confirm that pa1174686 is the image used -->

## Citation

GitHub shows a "Cite this repository" button based on [CITATION.cff](CITATION.cff). Please also cite Lyra 2.0:

```bibtex
@article{shen2026lyra2,
  title   = {Lyra 2.0: Explorable Generative 3D Worlds},
  author  = {Shen, Tianchang and Bahmani, Sherwin and He, Kai and Srinivasan, Sangeetha Grama and
             Cao, Tianshi and Ren, Jiawei and Li, Ruilong and Wang, Zian and Sharp, Nicholas and
             Gojcic, Zan and Fidler, Sanja and Huang, Jiahui and Ling, Huan and Gao, Jun and Ren, Xuanchi},
  journal = {arXiv preprint arXiv:2604.13036},
  year    = {2026}
}
```

## Acknowledgements

The joint project ANKER is funded by the German Federal Ministry of Research, Technology and Space (BMFTR).

The authors gratefully acknowledge the computing time made available to them on the high-performance computer at the NHR Center of TU Dresden. This center is jointly supported by the Federal Ministry of Research, Technology and Space of Germany and the state governments participating in the NHR ([www.nhr-verein.de/unsere-partner](https://www.nhr-verein.de/unsere-partner)).

The provenance analysis and the helper scripts were written with the assistance of Claude Opus 5.5 (Anthropic). 
