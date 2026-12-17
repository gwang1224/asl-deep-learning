# ASL hand gesture recognition

Classify static ASL letters with a baseline CNN and locate hands with a YOLO detector. The webcam demo combines both models. J and Z are excluded because they require motion.

```text
notebooks/       Dataset preparation, CNN training, and YOLO training
scripts/         Dataset download and webcam demo
models/          Baseline CNN and pretrained YOLO weights
data/           Local datasets (see data/README.md)
outputs/runs/    Training results, plots, and trained detector checkpoints
```

## Setup

Run from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Dependencies are unpinned; this is a starting environment specification rather than a lockfile.

## Webcam demo

```sh
python scripts/webcam_hand_detection.py
```

Allow camera access when prompted. Press Q or Escape to exit. The demo loads `models/baseline_cnn_asl_dataset_flipped.keras` and `outputs/runs/detect/hand_detection_fast/weights/best.pt`. Train notebook 05 first to generate the ignored classification model. Its file paths resolve relative to the script, so it can also run from another working directory.

## Notebooks and datasets

```sh
jupyter lab
```

For the original prepared-data workflow, run notebooks 01–03 in numerical order:

1. `notebooks/01_dataset_preparation.ipynb` excludes digits, J, and Z from an existing ASL split and creates a validation split. Read its move operations before running it.
2. `notebooks/02_dataset_exploration.ipynb` explores the prepared data, trains and evaluates the CNN, and saves `models/baseline_cnn.keras`.
3. `notebooks/03_yolo_hand_boundary_box.ipynb` trains and evaluates YOLO on EgoHands, saving runs to `outputs/runs/detect/`. Training currently selects Apple's MPS device; change `device` for other hardware.

For the original ASL-HG download, run `notebooks/04_asl_dataset_baseline_cnn.ipynb` independently. It reads `data/asl_dataset/`, excludes digits/J/Z, makes a seeded 80/10/10 image split per class without moving files, and trains the same CNN. It saves `models/baseline_cnn_asl_dataset.keras` and metrics, plots, predictions, and a split manifest in `outputs/asl_dataset_baseline/`. Signers may appear in all three subsets.

To include both hand orientations, run `notebooks/05_asl_dataset_horizontal_flip_cnn.ipynb`. It uses the same splits and CNN as notebook 04, with both the original and a horizontal flip of each training image (38,400 examples per epoch). Validation/test data stay unaugmented, and mirrored test accuracy is also reported separately. It saves `models/baseline_cnn_asl_dataset_flipped.keras` and `outputs/asl_dataset_baseline_flipped/`.

Notebook paths work from the repository root or `notebooks/`. ASL preparation expects `data/asl_processed/train/` and `data/asl_processed/test/`; that prepared dataset is not currently present. See [dataset notes](data/README.md).

The existing EgoHands download is in `data/EgoHands-Public-hand-only-3/`. To download it in a fresh checkout:

```sh
export ROBOFLOW_API_KEY='your-key'
python scripts/data_download.py
```

New datasets, experiment directories, model weights, caches, and local environment files are ignored by Git. Models and experiment files already tracked by Git remain versioned.
