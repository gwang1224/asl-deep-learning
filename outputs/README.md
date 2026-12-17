# Experiment outputs

`runs/` contains the existing Ultralytics training and validation results, preserved with their original directory names. The webcam demo uses `runs/detect/hand_detection_fast/weights/best.pt`.

Historical `args.yaml` files describe the original runs and may contain old paths. New runs from notebook 03 write here. New experiment directories are ignored by Git. Experiment files already tracked by Git remain versioned.

`asl_dataset_baseline/` contains notebook 04 results. `asl_dataset_baseline_flipped/` contains notebook 05 results from training on both original and horizontally flipped images. Each contains a split manifest, training history, test metrics, predictions, and plots. Notebook 05 also saves `training.csv` and separate mirrored-test accuracy.
