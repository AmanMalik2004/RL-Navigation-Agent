"""Command line: python -m gridpilot <command>"""

from __future__ import annotations

import argparse
import functools
import json
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gridpilot import __version__
from gridpilot.agents import AGENTS, make_agent
from gridpilot.training import SHAPINGS, Trainer, evaluate
from gridpilot.world import HAZARD, PRESETS, WALL, make_world

ROOT = Path(__file__).resolve().parent.parent
ARROWS = "^>v<"


def render(world, route) -> str:
    on_route = set(route)
    lines = []
    for r in range(world.rows):
        row = []
        for c in range(world.cols):
            s = r * world.cols + c
            row.append(
                "S" if s == world.start else "G" if s == world.goal
                else "#" if world.cells[s] == WALL else "~" if world.cells[s] == HAZARD
                else "*" if s in on_route else ".")
        lines.append(" ".join(row))
    return "\n".join(lines)


class _Handler(SimpleHTTPRequestHandler):
    """Serves web/ plus the Python package and results the page loads."""

    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                      ".mjs": "text/javascript", ".py": "text/x-python"}
    shared = {"/gridpilot/": ROOT / "gridpilot", "/eval/": ROOT / "eval"}

    def translate_path(self, path):
        clean = path.split("?")[0].split("#")[0]
        for prefix, folder in self.shared.items():
            if clean.startswith(prefix):
                name = clean[len(prefix):]
                # flat folders only, so nothing outside them can be reached
                if "/" not in name and "\\" not in name and name.endswith((".py", ".json")):
                    return str(folder / name)
                return str(folder / "missing")
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def open_when_ready(url: str, timeout: float = 120) -> None:
    """Open the page only once it answers, so the browser never shows an error."""
    def wait():
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                urllib.request.urlopen(url, timeout=2)
                webbrowser.open(url)
                return
            except OSError:
                time.sleep(0.5)

    threading.Thread(target=wait, daemon=True).start()


def server(port: int) -> ThreadingHTTPServer:
    handler = functools.partial(_Handler, directory=str(ROOT / "web"))
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def _parser():
    p = argparse.ArgumentParser(prog="gridpilot", description="Reinforcement learning on a grid.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="open the cockpit in your browser")
    serve.add_argument("--port", type=int, default=8020)
    serve.add_argument("--no-browser", action="store_true", help="do not open a browser tab")

    train = sub.add_parser("train", help="train in the terminal and print the route")
    train.add_argument("--algorithm", choices=AGENTS, default="q-learning")
    train.add_argument("--shaping", choices=SHAPINGS, default="potential")
    train.add_argument("--map", dest="preset", choices=PRESETS, default="random")
    train.add_argument("--rows", type=int, default=10)
    train.add_argument("--cols", type=int, default=10)
    train.add_argument("--density", type=float, default=0.2)
    train.add_argument("--slip", type=float, default=0.0)
    train.add_argument("--episodes", type=int, default=1000)
    train.add_argument("--seed", type=int, default=0)

    bench = sub.add_parser("benchmark", help="run the three experiments (a few minutes)")
    bench.add_argument("--maps", type=int, default=20)
    bench.add_argument("--episodes", type=int, default=600)
    bench.add_argument("--out", type=Path, default=ROOT / "eval" / "benchmark.json")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "serve":
            if port_in_use(args.port):
                raise ValueError(
                    f"port {args.port} is already in use (is another app still running?). "
                    f"Stop it, or pick another port: python -m gridpilot serve --port {args.port + 1}")
            httpd = server(args.port)
            url = f"http://127.0.0.1:{args.port}/"
            print(f"GridPilot -> {url}  (Ctrl+C to stop)", flush=True)
            if not args.no_browser:
                open_when_ready(url)
            print("The page loads Python for the browser from a CDN, so it needs internet once.")
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass
            return 0

        if args.command == "benchmark":
            from gridpilot.benchmark import run

            results = run(args.maps, args.episodes, log=lambda row: print(row, flush=True))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
            for row in results["shaping_effect"] + results["cliff"]:
                print(row)
            print(f"written to {args.out} after {results['seconds']} s")
            return 0

        world = make_world(args.preset, args.rows, args.cols, args.density, 0.0, args.slip, args.seed)
        agent = make_agent(args.algorithm, world.size, seed=args.seed)
        trainer = Trainer(world, agent, args.shaping, seed=args.seed + 1)
        arrived = sum(trainer.run_episode()[2] for _ in range(args.episodes))
        result = evaluate(world, agent.table())
        print(render(world, result["route"]))
        print(f"\nreached the goal in {arrived}/{args.episodes} training episodes")
        if result["reached"]:
            print(f"learned route: {result['length']} steps, shortest possible: {result['shortest']}")
        else:
            print("the learned policy does not reach the goal yet: train for longer")
        return 0
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
