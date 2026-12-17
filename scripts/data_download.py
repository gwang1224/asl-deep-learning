"""Download the EgoHands detection dataset into data/."""

import os
from pathlib import Path

from roboflow import Roboflow
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data/EgoHands-Public-hand-only-3"


def main():
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY before downloading the dataset.")
    if DATASET_DIR.exists():
        raise SystemExit(f"Dataset already exists: {DATASET_DIR}")

    DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("holeno").project("egohands-public-hand-only")
    project.version(3).download("yolov11", location=str(DATASET_DIR))

    # Ultralytics uses path as the base for all split paths.
    config_path = DATASET_DIR / "data.yaml"
    config = yaml.safe_load(config_path.read_text())
    config.update(
        path=str(DATASET_DIR),
        train="train/images",
        val="valid/images",
        test="test/images",
    )
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    main()
