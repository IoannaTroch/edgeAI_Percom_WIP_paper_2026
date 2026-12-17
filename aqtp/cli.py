import argparse
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from .data import load_casas_events, summarize_events, load_scenarios
from .workflow import TASKS, enumerate_placements
from .execution import MockExecutor
from .collection import collect
from .models import train_models
from .selection import rank_candidates
from .certification import certify

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(prog="aqtp")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo")
    p = sub.add_parser("inspect-casas")
    p.add_argument("--file", required=True)
    p.add_argument("--separator", default=None)
    p.add_argument("--timestamp-col", default="timestamp")
    p.add_argument("--sensor-col", default="sensor")
    p.add_argument("--value-col", default="value")

    p = sub.add_parser("collect")
    p.add_argument("--scenarios", required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--placement-limit", type=int, default=8)
    p.add_argument("--output", default="results/observations.csv")

    p = sub.add_parser("train")
    p.add_argument("--data", default="results/observations.csv")
    p.add_argument("--model-dir", default="models")

    p = sub.add_parser("recommend")
    p.add_argument("--data", default="results/observations.csv")
    p.add_argument("--scenario-file", required=True)
    p.add_argument("--model-dir", default="models")

    p = sub.add_parser("certify")
    p.add_argument("--successes", type=int, required=True)
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--required-lcb", type=float, default=0.95)

    args = parser.parse_args()

    if args.command == "inspect-casas":
        df = load_casas_events(args.file, args.separator, args.timestamp_col,
                               args.sensor_col, args.value_col)
        print(summarize_events(df))
    elif args.command == "demo":
        demo_scenarios = pd.DataFrame([
            {"scenario_id": f"demo_{i}", "group_id": f"home_{i}",
             "scenario_complexity": c, "input_size": n}
            for i, (c, n) in enumerate([
                (0.2, 1), (0.4, 2), (0.7, 3), (0.9, 4),
                (0.3, 1), (0.6, 2), (0.8, 3), (0.5, 2),
                (0.25, 1), (0.75, 4), (0.45, 2), (0.85, 3),
            ])
        ])
        # The first 8 placements keep this quick. Increase only for software testing.
        df = collect(demo_scenarios, MockExecutor(), "results/demo_synthetic.csv",
                     repeats=2, placement_limit=8)
        print(f"Wrote {len(df)} synthetic rows to results/demo_synthetic.csv")
        print("This demo dataset is synthetic and is not valid experimental evidence.")
        train_models("results/demo_synthetic.csv")
    elif args.command == "collect":
        scenarios = load_scenarios(args.scenarios)
        print("Using MockExecutor. Replace this in aqtp/cli.py before research collection.")
        collect(scenarios, MockExecutor(), args.output, args.repeats,
                args.placement_limit)
        print(f"Wrote observations to {args.output}")
    elif args.command == "train":
        train_models(args.data, args.model_dir)
    elif args.command == "recommend":
        scenarios = load_scenarios(args.scenario_file)
        result = rank_candidates(scenarios.iloc[0].to_dict(), args.model_dir)
        print(result[["placement_id", "predicted_accuracy",
                      "predicted_qos_probability", "screened_in"]].to_string(index=False))
        print("Screening only: predicted probability is not independent QoS certification.")
    elif args.command == "certify":
        print(certify(args.successes, args.trials, args.confidence, args.required_lcb))

if __name__ == "__main__":
    main()
