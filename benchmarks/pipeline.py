"""Run the study in explicit stages. See docs/replicate-study.md."""

import argparse
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from .study import PANELS

STAGES = (
    "fit",
    "calibrate",
    "score",
    "variants",
    "continuity",
    "source_views",
    "source_robustness",
    "report",
    "diagnose",
    "events",
    "outages",
    "feedback",
    "arrival_fit",
    "arrival",
    "competition_fit",
    "competition",
    "paired",
)
EXTRAS = ("quality", "prefix", "transport")


def execute(
    stage: str,
    root: Path,
    detector: str,
    panels: list[str],
    run: Callable[..., None],
    *,
    layouts: tuple[str, ...] = ("seven", "four"),
    variants: tuple[str, ...] = EXTRAS,
    out: Path | None = None,
    alternate: Path | None = None,
) -> None:
    """Each step is also an independently usable module invocation."""
    rt = detector == "rtdetr"
    suffix = "-rt" if rt else ""
    out = out or root / "reports"
    alternate = alternate or root / "rtdetr"
    if stage in ("fit", "arrival_fit", "competition_fit"):
        if panels:
            raise ValueError("Fitting stages do not accept evaluation panels")
    elif stage == "calibrate":
        if panels:
            raise ValueError("Calibration is confined to 020")
        panels = ["development"]
    elif not panels:
        raise ValueError("Specify one or more panels")
    elif len(set(panels)) != len(panels):
        raise ValueError("Duplicate panel")
    recordings = [s for p in panels for s in PANELS[p]]
    models = root / ("models-rt" if rt else "models-v1")
    vision = root / "models-dino"
    sequence = root / ("seq" + suffix)
    diffusion = root / ("diff-models" + suffix)
    validity = root / ("validity" + suffix)
    bridge = root / ("bridge" + suffix)
    study = root / ("study" + suffix)
    policy = root / ("policies" + suffix)
    fits = ["--models", models, "--diffusion", diffusion]
    inputs = ["--run", study, "--policy", policy]
    selected = ["--panels", *panels]
    where = out / detector
    if stage == "fit":
        run("train", "--out", models)
        if not rt:
            run("train", "--out", vision, "--vision")
            run("handoff", "fit", "--models", root / "handoffs")
        run("sequence", "--out", sequence / "camera")
        run("sequence", "--out", sequence / "single", "--single-unknown")
        run("diffusion", "--out", diffusion / "diffusion.json")
        run("diffusion", "--out", diffusion / "trajectory.json", "--trajectory")
        run("reliability", "--out", validity)
        run("bridge", "--out", bridge)
    if stage in ("score", "calibrate"):
        extra = [] if rt else ["--vision", vision]
        # Using --layout=<name> leaves the following positional subcommand unambiguous.
        for layout in layouts:
            run(
                "study",
                *inputs,
                f"--layout={layout}",
                "score",
                *recordings,
                *fits,
                "--sequence",
                sequence,
                *extra,
                "--full-baseline",
            )
            if stage == "calibrate":
                run("study", *inputs, f"--layout={layout}", "calibrate")
    if stage == "report":
        for layout in layouts:
            run("study", *inputs, f"--layout={layout}", "report", *panels, "--out", where / "main")
    if stage in ("variants", "calibrate", "report"):
        extras = {
            "quality": ["--reliability", validity],
            "prefix": [],
            "transport": ["--bridge", bridge],
        }
        mode = "report" if stage == "report" else "score"
        frozen = [] if stage == "calibrate" else ["--keep-calibration"]
        for layout in layouts:
            for group in variants:
                run(
                    group,
                    mode,
                    "--run",
                    root / (group + suffix),
                    "--reference",
                    study,
                    "--layout",
                    layout,
                    "--policy",
                    policy,
                    *fits,
                    *extras[group],
                    *selected,
                    "--out",
                    where / group,
                    *frozen,
                )
    if stage == "calibrate" and "seven" in layouts:
        run("continuity", "fit", "--root", root, "--detector", detector)
    if stage in ("continuity", "source_views", "source_robustness"):
        if "seven" not in layouts:
            raise ValueError(f"{stage} uses seven cameras")
        if stage != "continuity" and "development" in panels:
            raise ValueError("Source views cover only the four evaluation panels")
        followup = stage == "source_robustness"
        for operation in ("extend",) if followup else ("score", "report"):
            run(
                "source_views" if followup else stage,
                operation,
                "--root",
                root,
                "--detector",
                detector,
                *selected,
                "--out",
                where / stage,
            )
    if stage == "diagnose":
        run(
            "selectivity",
            *inputs,
            "--quality",
            root / ("quality" + suffix),
            *selected,
            "--out",
            where / "selectivity",
        )
        for routine in ("diagnostics", "drift"):
            run(routine, *inputs, *selected, "--out", where / routine)
        if not rt:
            run(
                "handoff",
                "report",
                "--models",
                root / "handoffs",
                *selected,
                "--out",
                out / "handoff",
            )
    if stage in ("competition_fit", "competition"):
        if "seven" not in layouts or not set(panels) <= {"historical", "stress"}:
            raise ValueError("Use the previously seen recordings with seven views for competition")
        for action in ("fit", "calibrate") if stage == "competition_fit" else ("report",):
            run(
                "competition",
                action,
                "--root",
                root,
                "--detector",
                detector,
                "--out",
                where,
                *(selected if panels else []),
            )
    if stage in ("arrival_fit", "arrival"):
        if "seven" not in layouts or not set(panels) <= {"historical", "stress"}:
            raise ValueError("Use earlier historical recordings for first-return analysis")
        operation = "fit" if stage == "arrival_fit" else "report"
        run(
            "arrival",
            operation,
            "--root",
            root,
            "--detector",
            detector,
            "--out",
            where / "arrival",
            *(selected if panels else []),
        )
    if stage == "feedback":
        if "seven" not in layouts or not set(panels) <= {"historical", "stress"}:
            raise ValueError("The review study uses seven cameras on previously seen recordings")
        run("feedback", "--root", root, "--detector", detector, *selected, "--out", where / stage)
    if stage == "paired":
        if rt:
            raise ValueError("Use the original cache as the reference for paired comparisons")
        run(
            "paired_detectors",
            *inputs,
            "--alternative",
            root / "study-rt",
            "--rt-policy",
            root / "policies-rt",
            *selected,
            "--out",
            out / "paired",
        )
        run("detection", "--alternative", alternate, *selected, "--out", out / "detectors.json")
        run(
            "failures",
            "--root",
            root,
            "--alternate",
            alternate,
            *selected,
            "--out",
            out / "failures",
        )
    if stage == "events":
        run("interruptions", *fits, "--policy", policy, *selected, "--out", where / "events")
    if stage == "outages":
        run(
            "gaps",
            *fits,
            "--reference",
            study,
            "--policy",
            policy,
            *selected,
            "--out",
            where / "outages",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--root", type=Path, default=Path(".local"))
    parser.add_argument("--cache", type=Path, help="Primary Intel input cache")
    parser.add_argument("--alternate", type=Path, help="RT-DETRv2 overlay")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--detector", choices=("intel", "rtdetr"), default="intel")
    parser.add_argument("--panels", nargs="+", choices=tuple(PANELS), default=[])
    parser.add_argument(
        "--layouts", nargs="+", choices=("seven", "four"), default=["seven", "four"]
    )
    parser.add_argument("--variants", nargs="*", choices=EXTRAS, default=EXTRAS)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print configuration and module calls"
    )
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    alternate = (args.alternate or root / "rtdetr").resolve()
    cache = alternate if args.detector == "rtdetr" else (args.cache or root / "cache").resolve()
    work = root / ("alt" if args.detector == "rtdetr" else "replication")
    env = dict(
        os.environ,
        MTMC_CACHE=str(cache),
        MTMC_RUN=str(work),
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    if args.stage in ("events", "outages") and "seven" not in args.layouts:
        parser.error("The interruption and controlled outage studies use seven views")
    if args.stage in ("diagnose", "paired") and len(set(args.layouts)) != 2:
        parser.error("Paired diagnostics use both layouts")
    print("MTMC_CACHE", cache, "MTMC_RUN", work, flush=True)

    def run(module: str, *values: str | Path) -> None:
        cmd = [sys.executable, "-u", "-m", f"benchmarks.{module}", *map(str, values)]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, env=env)

    execute(
        args.stage,
        root,
        args.detector,
        args.panels,
        run,
        layouts=tuple(args.layouts),
        variants=tuple(args.variants),
        out=args.out,
        alternate=alternate,
    )


if __name__ == "__main__":
    main()
