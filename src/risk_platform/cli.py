from __future__ import annotations

import argparse
import json
from pathlib import Path

from .batch import batch
from .data import ingest
from .experiment import evaluate, train


def main() -> None:
    parser = argparse.ArgumentParser(prog="risk")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("ingest").add_argument("--source", type=Path)
    commands.add_parser("train")
    commands.add_parser("evaluate")
    commands.add_parser("track")
    commands.add_parser("batch").add_argument("--input", type=Path, required=True)
    commands.add_parser("serve").add_argument("--port", type=int, default=8765)
    monitor = commands.add_parser("monitor")
    monitor.add_argument("--as-of-seconds", type=int, default=259200)
    monitor.add_argument("--without-labels", action="store_true")
    monitor.add_argument("--labels", type=Path)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(root), host="127.0.0.1", port=args.port)
        return
    if args.cmd == "ingest":
        result = ingest(root, args.source)
    elif args.cmd == "train":
        result = train(root)
    elif args.cmd == "evaluate":
        result = evaluate(root)
    elif args.cmd == "batch":
        result = batch(root, args.input)
    elif args.cmd == "monitor":
        from .monitor import monitor_report

        result = monitor_report(root, args.as_of_seconds, args.without_labels, args.labels)
    else:
        from .tracking import track

        result = track(root)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
