# Local datasets

- `EgoHands-Public-hand-only-3/`: hand bounding box detection dataset. Download with `python scripts/data_download.py` after setting `ROBOFLOW_API_KEY`.
- `asl_dataset/`: original ASL-HG image download, moved from Downloads. Images remain grouped in their original class folders. Notebook 04 reads these directly and creates in-memory 80/10/10 splits without changing the source files. Notebook 05 additionally includes an in-memory horizontal flip of each training image; flipped copies remain in the training subset.
- `asl_processed/`: classification data with `train/`, `val/`, and `test/` subdirectories, each containing letter folders. This dataset is not currently present in the repository. Notebook 01 expects existing `train/` and `test/` folders and creates `val/` by moving half of the test images.

Dataset contents are ignored by Git. The original ASL images are in `asl_dataset/`; they have not been split into training, validation, or test sets.

The EgoHands `data.yaml` stores the local absolute dataset path. If you relocate the checkout, update its `path` field before training.
