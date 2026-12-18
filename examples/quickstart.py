"""Run the full memory/model/tool loop locally, or connect a configured model."""

import argparse
import json
import math

from praxis.models import OpenAICompatibleModel

from example_support import OUTPUT, TASK, build_agent, print_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--values", nargs="+", type=float, help="use your own numeric measurements")
    parser.add_argument("--live", action="store_true", help="use the model configured through PRAXIS_* variables")
    args = parser.parse_args()
    if args.values is not None and not all(map(math.isfinite, args.values)):
        parser.error("--values accepts finite numbers only")
    model = OpenAICompatibleModel.from_env() if args.live else None
    agent = build_agent(model)
    task = TASK if args.values is None else (
        "Summarize these numeric measurements: " + json.dumps(args.values, allow_nan=False)
    )
    result = agent.run(task, checkpoint=OUTPUT / "quickstart.json")
    result.save_trace(OUTPUT / "quickstart-trace.json")
    print_result(result)
    print("Checkpoint:", OUTPUT / "quickstart.json")
    if result.status.value != "sealed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
