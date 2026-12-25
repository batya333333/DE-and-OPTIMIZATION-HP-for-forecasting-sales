import argparse
import logging
from pathlib import Path

import yaml

from log import configure_logging


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def main():
    parser = argparse.ArgumentParser(description="Sales forecast and hyperparameter search")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to YAML configuration.")
    parser.add_argument("--data", type=Path, help="Override the CSV path from the configuration.")
    parser.add_argument("--compare-bias", action="store_true", help="Compare calibrations for forecast bias.")
    parser.add_argument("--compare-direct", action="store_true", help="Compare direct and recursive forecasts.")
    args = parser.parse_args()

    try:
        config_path = args.config.resolve()
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("YAML configuration must be a mapping.")
        data_path = args.data or config_path.parent / config["data"]
        output_dir = config_path.parent / config["output_dir"]
        output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    configure_logging(output_dir)
    from experiment import run_experiment

    try:
        run_experiment(
            data_path, output_dir, config, compare_bias=args.compare_bias, compare_direct=args.compare_direct
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
