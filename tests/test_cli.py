import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_cli_runs_with_yaml_and_data_override(tmp_path):
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    config.update(data="missing.csv", horizon=3, cv_splits=1)
    config["model"].update(max_trees=8, early_stop_days=7, patience=3)
    config["search"].update(budget=4)
    config["search"]["de"].update(population_size=4)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    result = subprocess.run(
        [
            sys.executable, "-B", str(ROOT / "main.py"), "--config", str(config_path),
            "--data", str(ROOT / "mock_kaggle.csv"), "--compare-bias", "--compare-direct",
        ],
        cwd=tmp_path,
        env=dict(os.environ, MPLCONFIGDIR=str(tmp_path / "mpl")),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    outputs = tmp_path / "outputs"
    forecast = pd.read_csv(outputs / "forecast.csv")
    trials = pd.read_csv(outputs / "search_history.csv")
    assert len(forecast) == 3
    assert trials.groupby("method").size().to_dict() == {"DE": 4, "Random": 4}
    for name in ("convergence.png", "forecast.png", "metrics.png", "run.log"):
        assert (outputs / name).stat().st_size > 0
    comparison = outputs / "bias_comparison"
    assert len(pd.read_csv(comparison / "test_predictions.csv")) == 3
    candidates = pd.read_csv(comparison / "candidates.csv")
    assert candidates.groupby("family").size().to_dict() == {"Blended": 9, "Weekday mean": 3}
    assert (comparison / "comparison.png").stat().st_size > 0
    direct = outputs / "direct_comparison"
    assert pd.read_csv(direct / "metrics.csv")["method"].tolist() == ["Recursive", "Direct"]
    assert len(pd.read_csv(direct / "forecast.csv")) == 3
