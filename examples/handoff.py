"""Persist and load a structured handoff between agent roles."""

import json

from praxis import Envelope

from example_support import OUTPUT, TASK, build_agent


def main():
    result = build_agent().run(TASK)
    path = OUTPUT / "handoff.json"
    result.to_envelope(recipient="report-writer").save(path)
    handoff = Envelope.load(path)
    print(json.dumps(handoff.to_dict(), indent=2, ensure_ascii=False))
    print("\nSaved handoff:", path)


if __name__ == "__main__":
    main()
