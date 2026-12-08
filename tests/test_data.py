"""The train/val/test split is made by name, so no test name is ever seen in training."""
import pandas as pd
import pytest

from src.dataset import PROCESSED, TASKS, to_lower


@pytest.mark.parametrize("task", list(TASKS))
def test_no_name_in_two_splits(task):
    df = pd.read_csv(PROCESSED / f"{task}.csv", dtype=str, keep_default_na=False)
    assert set(df["split"]) == {"train", "val", "test"}
    # Lowercased like the model input: "Sinning" and "sinning" are the same name.
    splits_per_name = df.groupby(df["name"].map(to_lower))["split"].nunique()
    assert (splits_per_name == 1).all()
