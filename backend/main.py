from __future__ import annotations

import argparse
import asyncio
import os

from env_loader import load_environment
from simulator import AgentSimulator


def main() -> None:
    load_environment()
    parser = argparse.ArgumentParser(description="Generic async multi-agent simulator powered by Groq")
    parser.add_argument("--prompt", type=str, required=True, help="Any natural-language scenario")
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        help="Groq model name (or set GROQ_MODEL)",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="Optional override for number of simulation ticks",
    )
    args = parser.parse_args()

    try:
        simulator = AgentSimulator(model=args.model)
        result = asyncio.run(simulator.run(args.prompt, tick_override=args.ticks))
        print(result)
    except RuntimeError as err:
        print(f"Error: {err}")


if __name__ == "__main__":
    main()
