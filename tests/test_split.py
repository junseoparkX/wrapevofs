import pandas as pd
import pytest

from wrapevofs.config import SplitConfig
from wrapevofs.split import parse_split_ratio, train_test_split_frame


def test_parse_split_ratio_presets():
    assert parse_split_ratio("7:3") == 0.3
    assert parse_split_ratio("6:4") == 0.4
    assert parse_split_ratio("8:2") == 0.2


def test_train_test_split_frame_uses_ratio():
    df = pd.DataFrame(
        {
            "x1": range(100),
            "x2": range(100, 200),
            "target": [0, 1] * 50,
        }
    )
    split = train_test_split_frame(df, "target", SplitConfig(ratio="8:2"))
    assert len(split.X_train) == 80
    assert len(split.X_test) == 20


@pytest.mark.parametrize("columns", [["x", "target"], ["x", "sample_id"], [True, False, True]])
def test_explicit_features_cannot_reintroduce_excluded_columns(columns):
    df = pd.DataFrame({"x": range(20), "sample_id": range(20), "target": [0, 1] * 10})
    with pytest.raises(ValueError, match="feature_columns must exclude"):
        train_test_split_frame(
            df, "target", feature_columns=columns, drop_columns=["sample_id"]
        )


@pytest.mark.parametrize("features", [None, ["x"]])
def test_excluded_columns_stay_out_of_both_partitions(features):
    df = pd.DataFrame({"x": range(20), "sample_id": range(20), "target": [0, 1] * 10})
    split = train_test_split_frame(df, "target", feature_columns=features, drop_columns=["sample_id"])
    assert split.X_train.columns.tolist() == split.X_test.columns.tolist() == ["x"]
