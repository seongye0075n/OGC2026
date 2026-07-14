import argparse
import json
import pathlib
import sys


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent
    default_instance = root / "train" / "prob_1.json"

    parser = argparse.ArgumentParser(
        description="Run the baseline algorithm directly in Python and print feasibility."
    )
    parser.add_argument(
        "--instance",
        default=str(default_instance),
        help="Path to the problem JSON file.",
    )
    parser.add_argument(
        "--timelimit",
        type=float,
        default=60.0,
        help="Time limit in seconds.",
    )
    args = parser.parse_args()

    baseline_dir = root / "ogc2026" / "baseline"
    sys.path.insert(0, str(baseline_dir))

    from myalgorithm import algorithm
    from utils import check_feasibility

    instance_path = pathlib.Path(args.instance)
    with instance_path.open(encoding="utf-8") as f:
        prob = json.load(f)

    solution = algorithm(prob, args.timelimit)
    result = check_feasibility(prob, solution)

    print(f"instance={instance_path}")
    print(f"timelimit={args.timelimit}")
    print(result)


if __name__ == "__main__":
    main()
