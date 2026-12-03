import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_ROOT = Path(os.environ.get("COIN_DATA_DIR", PROJECT_ROOT / "data"))
REARRANGEMENT_DATA = DATA_ROOT / "object_rearrangement" / "training_dataset.pkl"


@pytest.fixture
def rearrangement_dataset():
    if not REARRANGEMENT_DATA.exists():
        pytest.skip(f"dataset not found: {REARRANGEMENT_DATA}")
    from diffuser.datasets.object_rearrangement import ObjectRearrangement
    return ObjectRearrangement(dataset_path=str(REARRANGEMENT_DATA))
