"""Command-line version of the application (the GUI is: streamlit run gui/app.py).

    python main.py                                   # chat in the terminal
    python main.py --yes "Apply association rule mining with min support 1%"   # answers every question with "yes"
"""
from __future__ import annotations

import argparse

from agents.main_agent import Orchestrator
from agents.user_channel import ConsoleChannel, ScriptedChannel
from core.events import EventLog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("message", nargs="?", help="first request to the main agent")
    parser.add_argument("--yes", action="store_true", help="answer every question of the main agent with 'yes'")
    parser.add_argument("--verbose", action="store_true", help="print the main agent's steps")
    args = parser.parse_args()

    events = EventLog()
    channel = ScriptedChannel() if args.yes else ConsoleChannel()
    orchestrator = Orchestrator(events, channel, verbose=args.verbose)
    print(f"Session log: {events.dir}")

    message = args.message
    while True:
        if not message:
            if args.yes:
                break
            message = input("\nyou> ").strip()
            if message.lower() in {"", "exit", "quit", "q"}:
                break
        print("\n[MAIN AGENT]", orchestrator.handle(message))
        message = None

    _, status, _ = events.snapshot()
    print("\nAgent summary (runs, total s, LLM calls, LLM s, tool s):")
    for name, st in status.items():
        print(f"  {name:22s} {st['status']:10s} runs={st['runs']} {st['seconds']:.1f}s "
              f"llm={st['llm_calls']} ({st['llm_seconds']:.1f}s) tools={st['tool_seconds']:.1f}s")


if __name__ == "__main__":
    main()
