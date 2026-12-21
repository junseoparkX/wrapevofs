import json

import pandas as pd
import pytest

from wrapevofs.pareto_cli import main


@pytest.fixture
def cli_args(tmp_path):
    train = tmp_path / "train.csv"
    pd.DataFrame({
        "id": range(24), "site": ["x", "y"] * 12,
        "a": [0, 1] * 12, "b": range(24), "c": [0, 1, 2] * 8,
        "label": ["neg", "pos"] * 12,
    }).to_csv(train, index=False, encoding="utf-8-sig")
    return [
        "--csv", str(train), "--target", "label", "--out", str(tmp_path / "out"),
        "--drop-columns", "id, site", "--population-size", "4", "--generations", "1",
        "--cv-folds", "2", "--n-estimators", "3", "--stability-repeats", "2",
        "--stability-trees", "3", "--band-min", "1", "--band-max", "2",
        "--random-state", "5", "--regret-tolerance", "0.02",
    ]


@pytest.mark.parametrize("extension", [None, "txt", "json"])
def test_cli_saves_training_search(tmp_path, cli_args, extension):
    if extension:
        path = tmp_path / f"reference.{extension}"
        path.write_text('["a", "b"]' if extension == "json" else "a\nb\n", encoding="utf-8-sig")
        cli_args.extend(["--reference-file", str(path)])
    assert main(cli_args) == 0
    out = tmp_path / "out"
    result = json.loads((out / "pareto.json").read_text(encoding="utf-8"))
    table = pd.read_csv(out / "candidates.csv")
    assert result["metadata"]["feature_names"] == ["a", "b", "c"]
    assert result["config"]["random_state"] == 5
    assert result["config"]["regret_tolerance"] == 0.02
    assert len(result["archive"]) == 4
    assert len(table) == 4 + bool(extension)
    if extension:
        assert result["reference"]["features"] == ["a", "b"]
    else:
        assert result["reference"] is None


@pytest.mark.parametrize("extra", [
    ["--drop-columns", "missing"], ["--drop-columns", "label"], ["--target", "absent"],
    ["--population-size", "1"], ["--reference-file", "missing-reference.txt"],
])
def test_bad_input_exits_without_saving(cli_args, tmp_path, extra):
    with pytest.raises(SystemExit) as caught:
        main(cli_args + extra)
    assert caught.value.code == 2
    assert not (tmp_path / "out").exists()


def test_reject_duplicate_target_column(tmp_path, cli_args, capsys):
    (tmp_path / "train.csv").write_text("id,site,label,label\n0,1,0,0\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(cli_args)
    assert "unique" in capsys.readouterr().err


def test_reject_invalid_reference_structure(tmp_path, cli_args, capsys):
    path = tmp_path / "ref.json"
    path.write_text('{"features":["a"]}', encoding="utf-8")
    with pytest.raises(SystemExit):
        main(cli_args + ["--reference-file", str(path)])
    assert "array of feature names" in capsys.readouterr().err
