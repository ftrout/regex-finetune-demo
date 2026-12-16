"""Where each dataset version keeps its data, results and models.

v1 is the original split. Its files stay where they were, so its committed
results can still be rescored. v2 is the rebuilt dataset; build_data.py writes
only v2. Models are kept apart because an adapter belongs to the split it was
trained on. The base model and the raw downloads are shared.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("v1", "v2")
DEFAULT_DATASET = "v2"
BASE_MODEL = ROOT / "models" / "base"
RAW = ROOT / "data" / "raw"


def _check(dataset):
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset}; expected one of {DATASETS}")


def data_dir(dataset):
    _check(dataset)
    return ROOT / "data" if dataset == "v1" else ROOT / "data" / dataset


def results_dir(dataset):
    _check(dataset)
    return ROOT / "results" if dataset == "v1" else ROOT / "results" / dataset


def models_dir(dataset):
    _check(dataset)
    return ROOT / "models" if dataset == "v1" else ROOT / "models" / dataset


def add_dataset_argument(parser):
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        default=DEFAULT_DATASET,
        help="dataset version: v2 (default) or the original v1 split",
    )
