"""Command line: ``annlab run WORKLOAD.yaml...``, ``annlab plot`` and ``annlab report``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def _json_default(o):
    if isinstance(o, range):
        return list(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"cannot serialise {type(o).__name__}")


def cmd_run(args) -> None:
    from .experiments import GT_CACHE, run_workload

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in args.workloads:
        spec = yaml.safe_load(Path(path).read_text())
        name = spec.get("name", Path(path).stem)
        print(f"running {name} ({spec['experiment']}) ...", flush=True)
        result = run_workload(spec, gt_cache=args.gt_cache or GT_CACHE)
        target = out / f"{name}.json"
        target.write_text(json.dumps(result, indent=1, default=_json_default))
        print(f"  {len(result['rows'])} rows in {result['wall_time_s']:.1f}s -> {target}", flush=True)


def cmd_plot(args) -> None:
    from .plots import plot_all

    for p in plot_all(Path(args.results), Path(args.out)):
        print(p)


def cmd_report(args) -> None:
    from .report import render

    text = render(Path(args.results))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="annlab")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run YAML workloads and write JSON results")
    run.add_argument("workloads", nargs="+")
    run.add_argument("--out", default="results")
    run.add_argument("--gt-cache", default=None)
    run.set_defaults(func=cmd_run)
    plot = sub.add_parser("plot", help="draw plots from JSON results")
    plot.add_argument("--results", default="results")
    plot.add_argument("--out", default="plots")
    plot.set_defaults(func=cmd_plot)
    report = sub.add_parser("report", help="print markdown tables from JSON results")
    report.add_argument("--results", default="results")
    report.add_argument("--out", default=None)
    report.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
