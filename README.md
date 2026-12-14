# PGFDet: Native Polar-Domain Geometric Fusion for Underwater RGB–Sonar Object Detection

This repository releases the **Challenging RGB–Sonar (C-RGBS)** benchmark assets (recording-disjoint splits, dual-view COCO annotations, native polar masks, and deterministic physical degradation scripts) together with the **dual-view detection outputs and CPU evaluation scripts** of **PGFDet** (`Ours-Y` and `Ours-R`).

> **Release Status**: The C-RGBS benchmark assets, degradation generation scripts, and full 9-scenario detection outputs of `Ours-Y` and `Ours-R` are available now. Full model training and inference code will be released upon paper acceptance.

<p align="center">
  <img src="assets/pipeline.png" width="95%" alt="Architecture overview of PGFDet"/>
</p>

---

## Repository Structure

```text
PGFDet/
├── assets/                                # Overview figures for documentation
├── crgbs/
│   ├── splits/
│   │   ├── recordings_split.json          # 15 train / 6 val / 9 test recording-disjoint splits
│   │   └── frame_manifest.jsonl           # 3,000 synchronized pairs referencing upstream UXO paths
│   ├── annotations/
│   │   ├── crgbs_rgb_{train,val,test}.json        # Refined RGB boxes (COCO format)
│   │   ├── crgbs_sonar_{train,val,test}.json      # 3D-projected full-body sonar boxes (COCO format)
│   │   └── polar_masks.tar.gz                     # 3,000 native polar full-body & visible-echo masks (.npz)
│   └── scripts/
│       └── generate_degradations.py       # Deterministic synthesis of Lv.1-3 RGB & Lv.1-2 Sonar
├── results/
│   ├── ours_y/                            # Ours-Y (YOLO26-s) 9-scenario COCO predictions + summary
│   ├── ours_r/                            # Ours-R (RT-DETR-l) 9-scenario COCO predictions + summary
│   └── eval_predictions.py                # Standalone CPU evaluator reproducing Table II metrics
├── requirements.txt
└── LICENSE
```

---

## 1. C-RGBS Benchmark Construction

<p align="center">
  <img src="assets/crgbs_construction.png" width="95%" alt="C-RGBS benchmark construction"/>
</p>

C-RGBS is built from 30 synchronized recordings (3,000 RGB–sonar frame pairs; 1,500 train / 600 val / 900 test across three UXO classes: `100lbs_bomb`, `15cm_mortar`, `20lbs_incendiary`) of the public [UXO dataset](https://zenodo.org/records/13778485) (Dahn *et al.*, OCEANS 2024). To respect upstream licensing and keep repository downloads lightweight, we do not redistribute raw UXO sensor frames.

### Step 1: Download Upstream UXO Recordings
1. Download the exported UXO recordings from Zenodo: https://zenodo.org/records/13778485
2. *(Optional, only required if re-rendering degraded Cartesian sonar `.png` images)* Clone the official UXO utility repository:
   ```bash
   git clone https://github.com/dfki-ric/uxo-dataset2024.git
   ```

### Step 2: Install Dependencies & Extract Polar Masks
```bash
pip install -r requirements.txt
tar -xzf crgbs/annotations/polar_masks.tar.gz -C crgbs/annotations/
```

### Step 3: Deterministically Generate Degraded Variants
```bash
python crgbs/scripts/generate_degradations.py \
    --uxo-root /path/to/uxo_zenodo_export \
    --manifest crgbs/splits/frame_manifest.jsonl \
    --out-dir /path/to/crgbs_degraded \
    --uxo-repo /path/to/uxo-dataset2024
```
This script reproduces:
- **RGB Level-1** (`rgb_level1`): Moderate turbidity (Beer–Lambert / Jaffe–McGlamery model with random veiling).
- **RGB Level-2** (`rgb_level2`): Severe non-uniform turbidity, forward scattering, particle backscatter, and sensor noise.
- **RGB Level-3** (`rgb_level3`, `val`/`test` only): Unseen near-zero visibility with dense turbidity and low-light sensor noise.
- **Sonar Level-1 & Level-2** (`sonar_raw_level1`, `sonar_raw_level2`, plus optional Cartesian renders): Gain errors, beam dropout, speckle, reverberation, multipath ghosts, and pulse smearing synthesized directly on raw polar range–beam arrays.

---

## 2. Reproducing PGFDet Detection Results (Table II)

Both `Ours-Y` (YOLO26-s) and `Ours-R` (RT-DETR-l) detection outputs across all 9 C-RGBS test scenarios (both RGB and sonar views) are provided in standard COCO format under `results/`. You can verify every Table II metric directly on CPU without downloading UXO images:

```bash
python results/eval_predictions.py
```

### Main Quantitative Summary on C-RGBS (Table II, %)

| Model | Backbone | Clean RGB AP | Clean Sonar AP | Deg. RGB Mean AP | Deg. RGB Mean AP50 | Deg. RGB Mean AP75 | Deg. RGB Lv.3 AP | Deg. RGB Lv.3 AP75 | Deg. Sonar Mean AP | Deg. Sonar Mean AP50 | Deg. Sonar Mean AP75 | Deg. Sonar Lv.2 AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours-Y** | YOLO26-s | 96.28 | 76.70 | 78.13 | 91.87 | 81.76 | 34.80 | 33.25 | 73.79 | 96.42 | 79.88 | 70.32 |
| **Ours-R** | RT-DETR-l | 97.92 | 79.35 | 79.18 | 91.51 | 82.81 | 36.28 | 36.60 | 75.56 | 97.15 | 82.50 | 70.52 |

<p align="center">
  <img src="assets/qualitative_comparison.png" width="95%" alt="Qualitative comparison on C-RGBS"/>
</p>

---

## Acknowledgments & Citation

The C-RGBS benchmark builds upon the synchronized underwater recordings, calibration matrices, and 3D target models from the UXO dataset:
```bibtex
@inproceedings{dahn2024uxo,
  author    = {Dahn, Nikolas and Firvida, Miguel Bande and Sharma, Proneet and Christensen, Leif and Geisle, Oliver and Mohrmann, Jochen and Frey, Torsten and Kumar Sanghamreddy, Prithvi and Kirchner, Frank},
  title     = {An Acoustic and Optical Dataset for the Perception of Underwater Unexploded Ordnance (UXO)},
  booktitle = {OCEANS 2024 - Halifax},
  year      = {2024},
  pages     = {1--6}
}
```
If you find C-RGBS or PGFDet helpful in your research, please cite our paper (BibTeX will be updated upon publication).
