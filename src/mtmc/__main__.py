"""One entry point for the research benchmark and single-query replay."""

import argparse
from pathlib import Path

from .download import fetch
from .model_io import MODELS
from .retrieval import METHODS as NEW_METHODS
from .runtime import JOBS, WORK
from .scoring import FINAL, METHODS


def main():
    parser = argparse.ArgumentParser(prog="python -m mtmc", description=__doc__)
    p = parser.add_subparsers(dest="task", required=True)
    data = p.add_parser("inputs", help="Verify pinned inputs or retrieve missing ones")
    data.add_argument("--download", action="store_true", help="Opt in to external retrieval")
    data.add_argument("--workers", type=int, default=2)
    data.add_argument(
        "--which", choices=["small", "video", "example", "all", "study"], default="all"
    )
    data.add_argument(
        "--videos",
        nargs="+",
        help="With --which study, fetch all labels and only these video recording IDs",
    )
    bench = p.add_parser("benchmark", help="Run all five test layouts and aggregate")
    bench.add_argument(
        "--refit", action="store_true", help="Fit using the earlier recordings in your cache"
    )
    bench.add_argument("--out", type=Path, default=WORK / "results")
    forecast = p.add_parser(
        "handoff", help="Estimate the next view conditional on a known CHIRLA departure"
    )
    forecast.add_argument("--layout", choices=["four", "seven"], default="seven")
    forecast.add_argument(
        "--exit",
        action="append",
        type=int,
        nargs=5,
        required=True,
        metavar=("CAMERA", "LEFT", "TOP", "RIGHT", "BOTTOM"),
    )
    forecast.add_argument("--models", type=Path, default=MODELS / "handoffs.json")
    one = p.add_parser("search", help="Search a CHIRLA recording from one frame and xyxy box")
    one.add_argument(
        "--recording",
        choices=tuple("000 001 002 004 006 007 020 024 025 026".split()),
        required=True,
    )
    one.add_argument("--camera", type=int, required=True)
    one.add_argument("--layout", choices=["four", "seven"], default="four")
    one.add_argument("--frame", type=int, required=True, help="1-based source frame at 30 FPS")
    one.add_argument(
        "--box", type=int, nargs=4, required=True, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM")
    )
    one.add_argument("--method", choices=(*METHODS, "all", *NEW_METHODS), default="all")
    one.add_argument("--policy", choices=["balanced", "strict"], default="balanced")
    one.add_argument("--models", type=Path, default=MODELS)
    one.add_argument(
        "--paths",
        action="store_true",
        help="Also decode five full R2 histories and diverse alternatives",
    )
    one.add_argument(
        "--confirm",
        nargs=6,
        type=int,
        metavar=("SECOND", "CAMERA", "X1", "Y1", "X2", "Y2"),
        help="An exact review option after human confirmation",
    )
    one.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.task == "inputs":
        fetch(a.which, a.download, a.workers, videos=a.videos)
    elif a.task == "handoff":
        import json

        import numpy as np

        from .handoff import Forecast, next_view

        values = json.loads(a.models.read_text())
        model = Forecast.load(values["layouts"][a.layout])
        try:
            result = next_view(model, np.asarray(a.exit))
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(result, allow_nan=False, indent=2))
    elif a.task == "search":
        from threadpoolctl import threadpool_limits

        from .runtime import LAYOUT
        from .search import private_write, query

        if a.camera not in LAYOUT[a.layout]:
            parser.error("Choose a camera from the selected layout")
        if (a.paths or a.confirm) and (a.policy != "balanced" or a.method not in ("all", FINAL)):
            parser.error("Paths and review require the balanced reranked or all setting")
        if a.out.exists():
            parser.error("Choose a new output path")
        with threadpool_limits(limits=1):
            private_write(
                a.out,
                query(
                    a.recording,
                    a.layout,
                    a.camera,
                    a.frame,
                    a.box,
                    a.method,
                    a.policy,
                    a.models,
                    a.paths,
                    a.confirm,
                ),
            )
        print("Saved private search to", a.out)
    else:
        import shutil

        from .benchmark import evaluate_day, fit_models
        from .evaluate import publish
        from .model_io import FrozenTrees

        if a.refit:
            app, ranker, _ = fit_models()
        else:
            app = FrozenTrees(MODELS / "appearance.npz")
            ranker = FrozenTrees(MODELS / "reranker.npz")
            if MODELS.resolve() != (WORK / "models").resolve():
                shutil.copytree(MODELS, WORK / "models", dirs_exist_ok=True)
        for recording, layout in JOBS[1:]:
            evaluate_day(recording, layout, app, ranker)
        publish(a.out)


if __name__ == "__main__":
    main()
