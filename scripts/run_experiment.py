"""Reproducible entry point: prepare -> development -> final."""
import argparse
from pathlib import Path

from adaptive_stat_arb.experiments import evaluate, load_config, prepare

parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=["prepare", "development", "final"])
parser.add_argument("--config", default="configs/full_strategy.yaml")
parser.add_argument("--prepared", default="artifacts/prepared_v1")
parser.add_argument("--output", required=True)
args = parser.parse_args()
config = load_config(args.config)
if args.phase == "prepare":
    prepare(config, Path(args.output))
else:
    evaluate(config, Path(args.prepared), Path(args.output), args.phase)
