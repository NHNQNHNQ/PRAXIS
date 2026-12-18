"""Command-line entry points for configured agents and saved sessions."""

import argparse
import json
import sys

from .domains import DOMAINS
from .memory import MemoryStore
from .models import ModelError, OpenAICompatibleModel
from .numeric import numeric_policy, numeric_tools
from .policy import Phase
from .runtime import Agent
from .session import Session


def main():
    parser = argparse.ArgumentParser(prog="praxis", description="Scientific agents with structured memory and traceable execution")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("domains", help="list domain identifiers")
    inspect = commands.add_parser("inspect", help="inspect a saved session")
    inspect.add_argument("checkpoint")
    run = commands.add_parser("run", help="run a task with a model configured through PRAXIS_* variables")
    run.add_argument("task")
    run.add_argument("--name", default="praxis-agent")
    run.add_argument("--domain", choices=DOMAINS, default="omics")
    run.add_argument("--memory", help="directory containing JSON memory records")
    run.add_argument("--require-tool", choices=numeric_tools().names,
                     help="enable a local tool and require its verified result (omics)")
    run.add_argument("--checkpoint", default="runs/session.json")
    run.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()
    try:
        if args.command == "domains":
            print("\n".join(DOMAINS))
        elif args.command == "inspect":
            session = Session.load(args.checkpoint)
            print(json.dumps({
                "agent": session.agent,
                "domain": session.domain,
                "phase": session.phase.value,
                "status": session.status.value,
                "steps": session.steps,
                "output": session.output,
                "retrieval": next((e for e in session.trace if e["event"] == "retrieved"), None),
                "tool_calls": [row["call_id"] for row in session.evidence
                               if row["kind"] == "tool_result"],
            }, indent=2, ensure_ascii=False))
        else:
            memory = MemoryStore.from_directory(args.memory) if args.memory else None
            tools = numeric_tools() if args.require_tool else None
            policy = numeric_policy()
            if tools:
                decision = policy.check(args.require_tool, Phase.EXECUTE, tools.names,
                                        domain=args.domain)
                if not decision.allowed:
                    raise ValueError(decision.reason)
            agent = Agent(name=args.name, domain=args.domain, model=OpenAICompatibleModel.from_env(),
                          memory=memory, max_steps=args.max_steps, tools=tools, policy=policy,
                          required_tool=args.require_tool)
            result = agent.run(args.task, checkpoint=args.checkpoint)
            if result.status.value != "sealed":
                detail = result.output or result.session.trace[-1].get("message", result.status.value)
                print(f"PRAXIS: {detail}", file=sys.stderr)
                return 1
            print(result.output)
            return 0
        return 0
    except (OSError, ValueError, ModelError) as error:
        print(f"PRAXIS: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
