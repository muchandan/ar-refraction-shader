# AR Refraction Shader — Volumetric Liquid Crystal over 6DoF ArUco

**Real-time OpenGL 3.3 Core AR rendering study combining ArUco `SOLVEPNP_IPPE_SQUARE` tracking, `SO(3)` SVD rotation smoothing, and a 4-pass custom GLSL ray-marched refractive liquid crystal with chromatic-dispersion ground caustics.**

---

## Preview

<div align="center">
<table>
  <tr>
    <th align="center" width="65%">Live Demo</th>
    <th align="center" width="35%">High-Res Still</th>
  </tr>
  <tr>
    <td align="center"><img src="assets/ar_refraction_demo.gif" alt="Volumetric Liquid Crystal AR Demo" width="640" /></td>
    <td align="center"><img src="assets/ar_refraction_preview.png" alt="Volumetric Liquid Crystal Refraction &amp; Ground Caustics" width="340" /></td>
  </tr>
</table>
</div>

---

## Shader & Rendering Pipeline

```text
  Camera Frame (V4L2 / DShow / AVFoundation / Video / Image)
       │
       ├──► ArUco Detector (`DICT_6X6_250` default) ─► `solvePnP(IPPE_SQUARE)` + `smooth_rvec()` (SVD on SO(3))
       │
       └──► 4-Pass OpenGL 3.3 Core Render Graph (aspect-locked letterbox viewport)
              1. Background Pass      (`BG_VS`/`BG_FS`): Uploads live BGR->RGB frame to `bg_tex`
              2. Ground Caustics Pass (`SHADOW_VS`/`SHADOW_FS`): Directional shadow + RGB dispersion caustics
              3. Ambient Motes Pass   (`MOTE_VS`/`MOTE_FS`): Instanced additive dust particles (`glDrawArraysInstanced`)
              4. Crystal Volume Pass  (`CUBE_VS`/`CUBE_FS`, back-face culled):
                 - Ray-box exit intersection (`rayBoxExit`) & Snell refraction (`GLASS_IOR = 1.48`, `LIQUID_IOR = 1.333`)
                 - Bounce-coupled liquid slosh & meniscus physics (`evalMeniscusTilt`, `LIQUID_FILL_RATIO = 0.52`)
                 - Screen-space background refraction sampling (`bg_tex`), thin-film iridescence, and unseen virtual overhead lighting
```

---

## Repository Structure

```text
ar-refraction-shader/
├── assets/         # Demo GIF and high-res preview still
├── main.py         # CLI entry, cross-platform camera/media source, OpenGL 3.3 render loop
├── shaders.py      # Custom GLSL 330 shaders (background, volumetric crystal, caustics, motes)
├── transforms.py   # SO(3) SVD smoothing, breathing/levitation kinematics, MV & light transforms
├── geometry.py     # VAOs/VBOs/EBOs for background quad, ground shadow plane, cube mesh, and motes
├── config.py       # Marker sizing, optical IOR/caustic constants, and motion tuning
├── requirements.txt
└── LICENSE
```

---

## Setup & Usage

```bash
git clone https://github.com/muchandan/ar-refraction-shader.git
cd ar-refraction-shader
pip install -r requirements.txt
```

Run on live camera, video file, or printed `DICT_6X6_250` test image:

```bash
# Default camera (index 0)
python3 main.py

# Linux V4L2 device, Windows index, recorded clip, or still marker image
python3 main.py --source /dev/video0
python3 main.py --source /dev/video1 --mirror auto
python3 main.py --source clip.mp4 --dict AUTO --marker-size 0.07 --hfov 65
python3 main.py --source marker_sample.png
```

Press **`M`** to toggle horizontal un-mirroring manually, and **`ESC`** or **`q`** (or close the window) to exit cleanly.

---

## License

MIT License — see [LICENSE](LICENSE).
