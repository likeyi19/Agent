"""Entry points share configuration and implementation with python -m web."""
import argparse
import json
import os
from pathlib import Path

from storage.config import DEFAULT_CONFIG


def main():
    from scripts.initialize import initialize_catalog
    from web.__main__ import serve

    parser = argparse.ArgumentParser(prog="agent")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Create a private config if missing and register tools and resources")
    web = commands.add_parser("web", help="Start the Web workspace")
    for command in (init, web):
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    web.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "web":
        serve(args.config, args.port)
    else:
        path = args.config.expanduser().resolve()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            template = Path(__file__).resolve().parents[1] / "config.example.json"
            # A wheel installation does not include repository-level files.
            content = template.read_bytes() if template.is_file() else (json.dumps({
                "mode": "local", "data_root": "../agent-data", "openai_api_key": "",
                "model": "gpt-6.2-sol", "reasoning_effort": "medium",
            }, indent=2) + "\n").encode()
            with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
                f.write(content)
            print(f"Created {path}")
        initialize_catalog(path)
