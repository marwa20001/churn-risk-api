"""Train the model and write the bundle plus an evaluation report.

    python -m churnapi.train --data data/raw/Telco-Customer-Churn.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from . import data
from .model import train


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(data.DEFAULT_PATH))
    ap.add_argument("--out", default="models/churn_model.joblib")
    ap.add_argument("--report", default="results/metrics.json")
    ap.add_argument("--offer-cost", type=float, default=10.0)
    ap.add_argument("--saved-value", type=float, default=200.0)
    ap.add_argument("--success-rate", type=float, default=0.3)
    args = ap.parse_args(argv)

    path = Path(args.data)
    if not path.exists():
        print(f"Downloading dataset to {path} ...")
        data.download(path)
    df = data.load(path)
    model, report = train(df, args.offer_cost, args.saved_value, args.success_rate)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
