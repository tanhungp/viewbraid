"""Collect the named aggregate reports, cross-check denominators and expose tidy tables."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

DEFAULT = Path("benchmarks/results/study")
SOURCE_GROUPS = ("source_views", "source_robustness")
COMPETITION = ("competition", "competition_views")
GROUPS = (
    "main",
    "quality",
    "transport",
    "projection",
    "prefix",
    "continuity",
    "arrival",
    *COMPETITION,
    *SOURCE_GROUPS,
)
PANELS = ("primary", "same_day", "development", "historical", "stress")
SINGLES = ("006", "007", "001", "002", "025", "026")
DETECTORS = ("intel", "rtdetr")
LAYOUTS = ("seven", "four")
POLICIES = ("policy", "strict_policy", "matched", "matched_per_query")
ARCHIVE = "aggregates.json.gz"


def expected() -> list[str]:
    """Only panel reports. No query-level files or per-person tables."""
    names = ["detectors"]
    for label in PANELS:
        names.append(f"failures/{label}")
        for layout in LAYOUTS:
            for kind in ("paired", "handoff"):
                names.append(f"{kind}/{label}_{layout}")
    for sensor in DETECTORS:
        for label in PANELS:
            names.append(f"{sensor}/diagnostics/{label}")
            if label in ("historical", "stress"):
                names.append(f"{sensor}/feedback/{label}")
            if label in ("primary", "same_day"):
                names.append(f"{sensor}/events/events_{label}")
            if label in ("primary", "same_day", "historical"):
                names.extend(
                    f"{sensor}/outages/{label}_{t}" for t in ("exact", "outage_5", "outage_20")
                )
            for layout in LAYOUTS:
                for kind in (*GROUPS, "drift", "selectivity"):
                    if kind in SOURCE_GROUPS and (layout != "seven" or label == "development"):
                        continue
                    if kind == "competition_views" and label == "development":
                        continue
                    if kind in ("arrival", *COMPETITION) and (
                        layout != "seven" or label in ("primary", "same_day")
                    ):
                        continue
                    if kind == "continuity" and layout != "seven":
                        continue
                    if kind == "projection" and (
                        sensor != "intel" or label in ("primary", "same_day")
                    ):
                        continue
                    names.append(f"{sensor}/{kind}/{label}_{layout}")
        for single in SINGLES:
            names.extend(f"{sensor}/main/{single}_{layout}" for layout in LAYOUTS)
    return sorted(names)


def check_cost(c: dict, a: dict, *, n: int | None = None) -> None:
    if (
        c["elapsed"] != a["elapsed"]
        or c["visible"] != a["visible"]
        or c["claims"] != c["wrong"] + c["correct"]
        or c["claims"] > c["elapsed"]
        or c["wrong"] != c["rival"] + c["unmatched"]
        or c["correct"] > a["top1"]
        or c["longest_same_rival"] > c["longest_wrong"]
        or (n is not None and n != c["claims"])
    ):
        raise ValueError("Inconsistent decision costs")


def check_panel(data: dict) -> None:
    methods = data["methods"]
    reference = methods["gallery10"]["all"]
    for name, row in methods.items():
        all_ = row["all"]
        if any(
            all_[k] != reference[k]
            for k in ("queries", "elapsed", "visible", "possible", "windows")
        ):
            raise ValueError(f"Different candidate population for {name}")
        if not (
            0
            <= all_["top1"]
            <= all_["top3"]
            <= all_["top5"]
            <= all_["possible"]
            <= all_["visible"]
            <= all_["elapsed"]
            and all_["verified"] <= all_["intact"] <= all_["windows"]
        ):
            raise ValueError(f"Ranking bounds violated by {name}")
        for mode in POLICIES:
            n = (
                reference["accepted"]
                if mode.startswith("matched")
                else all_["strict" if mode == "strict_policy" else "accepted"]
            )
            check_cost(row[mode], all_, n=n)
        for group, event in row["events"].items():
            if not (
                event["stable_2"]
                <= event["accepted_5"]
                <= event["top1_5"]
                <= event["top5_5"]
                <= event["possible"]
                <= event["visible"]
                <= event["episodes"]
                and event["rival_seconds"]
                <= event["wrong_seconds"]
                <= event["claim_seconds"]
                <= 5 * event["episodes"]
            ):
                raise ValueError(f"Incorrect recovery denominator in {name}/{group}")
            if not group.startswith("own_"):
                control = methods["gallery10"]["events"][group]
                if any(event[k] != control[k] for k in ("episodes", "visible", "possible")):
                    raise ValueError(f"Changed follow-up windows for {name}/{group}")


def check_feedback(groups: dict, original: dict) -> None:
    if set(groups) != {"uncertainty", "random"}:
        raise ValueError("Missing review control")
    for group in groups.values():
        r = group["reviews"]
        if not (
            r["queries"] == original["queries"]
            and r["requests"] == r["confirmations"] + r["declines"]
            and r["confirmations"] == r["first_correct"] + r["corrected_first"]
            and 0 <= r["confirmations"] <= r["eligible"] <= r["requests"] <= r["queries"]
            and r["requests"] <= r["suggestions"] <= 5 * r["requests"]
        ):
            raise ValueError("Inconsistent review counts")
        elapsed = original["elapsed"] - r["requests"]
        for exclusion in ("exclude_tick", "exclude_nearby"):
            items = group[exclusion]
            if set(items) != {"original", "confirmed", "replace", "trust_first", "adverse"}:
                raise ValueError("Missing review strategy")
            ref = items["original"]["all"]
            if (
                ref["queries"] != r["queries"]
                or not elapsed - (10 * r["requests"] if exclusion == "exclude_nearby" else 0)
                <= ref["elapsed"]
                <= elapsed
            ):
                raise ValueError("Incorrect review exclusion")
            for row in items.values():
                a = row["all"]
                if any(
                    a[k] != ref[k] for k in ("queries", "elapsed", "visible", "possible", "windows")
                ):
                    raise ValueError("Different review population")
                check_cost(row["policy"], a, n=a["accepted"])
                for mode in ("matched", "matched_per_query"):
                    check_cost(row[mode], a, n=ref["accepted"])


def check_outages(report: dict, *, exact: bool) -> None:
    """Every method receives identical starts and windows on both sides of each gap."""
    if set(report["methods"]) != {
        "gallery10",
        "diffusion",
        "listwise",
        "listwise_generic",
        "association",
        "association_generic",
    }:
        raise ValueError("Incomplete outage methods")
    starts = sum(c["starts"] for c in report["sessions"].values())
    events = sum(c["events"] for c in report["sessions"].values())
    control = report["methods"]["gallery10"]
    for name, item in report["methods"].items():
        for k in ("complete", "modified"):
            row = item[k]
            if (
                row["queries"] != starts
                or row["correct"] + row["wrong"] != row["accepted"]
                or any(
                    row[j] != control[k][j] for j in ("visible", "possible", "elapsed", "windows")
                )
            ):
                raise ValueError(f"Changed outage population for {name}")
        if exact != ("crossing" not in item) or (exact and events):
            raise ValueError("Unexpected outage windows")
        if exact:
            continue
        for key in ("continuous", "removed"):
            c = item["crossing"][key]
            reference = control["crossing"]["continuous"]
            if any(
                c[j] != reference[j]
                for j in ("visible", "possible", "visible_seconds", "possible_seconds")
            ) or not (
                c["episodes"] == events
                and c["elapsed"] == 5 * events
                and c["stable_2"]
                <= c["accepted_5"]
                <= c["top1_5"]
                <= c["top5_5"]
                <= c["possible"]
                <= c["visible"]
                <= events
                and c["claims"] == c["correct"] + c["wrong"]
                and c["rival"] <= c["wrong"] <= c["claims"] <= c["elapsed"]
                and c["correct"]
                <= c["hits"]
                <= c["possible_seconds"]
                <= c["visible_seconds"]
                <= c["elapsed"]
            ):
                raise ValueError(f"Unpaired outage follow-up for {name}")


def check_arrivals(panel: dict, fragments: dict) -> None:
    """Do not let the number of representable fragment links change the denominator."""
    if set(panel) != set(fragments):
        raise ValueError("Missing arrival recording")
    for s, variants in panel.items():
        first = fragments[s]["bridge"]
        if set(variants) != {"arrival", "arrival_generic", "arrival_permuted", "starts_only"}:
            raise ValueError("Missing arrival control")
        for k, row in variants.items():
            groups = row["groups"]
            if (
                row["observed"] != first["observed"]
                or row["tracks"] != first["tracks"]
                or groups["all"]["ends"] != first["later_match"]
                or groups["fresh"]["ends"] != first["eligible"]
                or row["observed"] != groups["all"]["ends"] + row["terminal"]
                or row["terminal_links"] > row["terminal"]
                or row["ungraded_links"] > row["tracks"] - row["observed"]
                or (k == "starts_only" and groups["ongoing_only"]["top5"])
            ):
                raise ValueError("Inconsistent arrival population or eligibility")
            for field, total in groups["all"].items():
                if total != groups["fresh"][field] + groups["ongoing_only"][field]:
                    raise ValueError("Inconsistent arrival groups")
            for name, item in groups.items():
                if item["ends"] != variants["arrival"]["groups"][name]["ends"] or not (
                    item["correct"] <= item["top1"] <= item["top5"] <= item["ends"]
                    and item["correct"] <= item["claims"] <= item["ends"]
                ):
                    raise ValueError("Inconsistent arrival outcomes")


def check_sources(panel: dict) -> None:
    """Count every possible origin, including ungraded links and unscored endpoints."""
    reports = panel["source_validity"]
    if set(reports) != set(panel["endpoints"]):
        raise ValueError("Missing source validity report")
    for s, groups in reports.items():
        row = panel["endpoints"][s]["arrival"]
        for key, n in (
            ("matched", row["observed"]),
            ("unmatched", row["tracks"] - row["observed"]),
        ):
            score = groups[key]["mean_probability"]
            if groups[key]["count"] != n or (
                (score is not None) if n == 0 else (score is None or not 0 <= score <= 1)
            ):
                raise ValueError("Invalid source validity denominator or probability")


def check_competition(panel: dict, prior: dict) -> None:
    methods = panel["methods"]
    names = ("gallery10", "listwise", "association")
    if set(methods) != set(names) | {
        "independent",
        "competition",
        "competition_generic",
        "listwise_competition",
    }:
        raise ValueError("Missing competition comparison")
    for method in names:
        for key in ("all", "paired", "events", *POLICIES):
            if methods[method][key] != prior["methods"][method][key]:
                raise ValueError("Changed competing-query reference")
    info = panel["diagnostics"]
    group = info["sources"].values()
    for field, key in (("starts", "queries"), ("visible", "visible")):
        if sum(v[field] for v in group) != methods["gallery10"]["all"][key]:
            raise ValueError("Inconsistent source partition")
    for method, record in methods.items():
        for key in ("top1", "rival"):
            if sum(v["methods"][method][key] for v in group) != record["all"][key]:
                raise ValueError("Inconsistent source outcome")
        for v in group:
            if not (
                0 <= v["methods"][method]["source_rival"] <= v["methods"][method]["rival"]
                and 0 <= v["peers"] <= v["boxes"]
            ):
                raise ValueError("Inconsistent source rival count")
        span = panel["longest_rival"][method]
        if (span or {}).get("seconds", 0) != record["policy"]["longest_same_rival"]:
            raise ValueError("Inconsistent competing-query rival span")
        if span:
            for item in span["outcomes"].values():
                if (
                    sum(item[k] for k in ("correct", "unmatched", "rival", "unknown"))
                    != span["seconds"]
                ):
                    raise ValueError("Inconsistent competing-query interval")
    for run in info["solver"].values():
        if (
            not 0 <= run["converged"] <= methods["gallery10"]["all"]["queries"]
            or run["max_residual"] < 0
        ):
            raise ValueError("Invalid solver diagnostics")


def validate(data: dict) -> None:
    if sorted(data) != expected():
        raise ValueError("Expected the full set of aggregate reports")
    for path, panel in data.items():
        parts = path.split("/")
        if len(parts) == 3 and parts[1] in COMPETITION:
            baseline = "main" if parts[1] == "competition" else "source_robustness"
            check_competition(panel, data[f"{parts[0]}/{baseline}/{parts[2]}"])
        if len(parts) == 3 and parts[1] == "arrival":
            prior = data[f"{parts[0]}/transport/{parts[2]}"]
            check_arrivals(panel["endpoints"], prior["fragments"])
            check_sources(panel)
            if set(panel["methods"]) != {
                "gallery10",
                "listwise",
                "bridge",
                "arrival",
                "arrival_generic",
                "arrival_permuted",
                "starts_only",
                "arrival_local",
                "arrival_weighted",
                "arrival_local_weighted",
            }:
                raise ValueError("Missing arrival comparison")
            for method in ("gallery10", "listwise", "bridge"):
                if any(
                    panel["methods"][method][key] != prior["methods"][method][key]
                    for key in ("all", "matched", "policy")
                ):
                    raise ValueError("Changed reference in the first-return study")
        if len(parts) == 3 and parts[1] == "outages":
            check_outages(panel, exact=parts[2].endswith("_exact"))
        if len(parts) == 3 and parts[1] == "feedback":
            original = data[f"{parts[0]}/main/{parts[2]}_seven"]["methods"]["listwise"]["all"]
            check_feedback(panel, original)
        if len(parts) == 3 and parts[1] in GROUPS:
            check_panel(panel)
        if len(parts) == 3 and parts[1] == "source_robustness":
            first = data[f"{parts[0]}/source_views/{parts[2]}"]
            for name in ("gallery10", "listwise"):
                if first["methods"][name] != panel["methods"][name]:
                    raise ValueError("Follow-up altered an existing comparison")
        if len(parts) == 3 and parts[1] in SOURCE_GROUPS:
            for group in ("by_camera", "by_recording"):
                for method, row in panel["methods"].items():
                    for k in (
                        "queries",
                        "visible",
                        "elapsed",
                        "possible",
                        "top1",
                        "top5",
                        "accepted",
                        "rival",
                    ):
                        if (
                            sum(m["methods"][method][k] for m in panel[group].values())
                            != row["all"][k]
                        ):
                            raise ValueError(f"Invalid starting view total for {path}/{method}/{k}")
            if parts[0] == "intel":
                for key, item in panel["by_camera"].items():
                    peer = data["rtdetr/source_views/" + parts[2]]["by_camera"][key]
                    for k in ("queries", "visible", "elapsed", "windows"):
                        if item["methods"]["gallery10"][k] != peer["methods"]["gallery10"][k]:
                            raise ValueError(f"Changed starting camera population for {path}")
    for sensor in DETECTORS:
        for label in PANELS:
            for layout in LAYOUTS:
                stem = f"{label}_{layout}"
                ref = data[f"{sensor}/main/{stem}"]
                for extra in ("quality", "transport", "projection", "continuity"):
                    branch = data.get(f"{sensor}/{extra}/{stem}")
                    if branch is None:
                        continue
                    for k in ("listwise", "gallery10", "diffusion"):
                        if ref["methods"][k]["all"] != branch["methods"][k]["all"]:
                            raise ValueError(
                                f"Changed reference for {extra} on {sensor}/{stem}/{k}"
                            )
                for k, record in data[f"{sensor}/selectivity/{stem}"].items():
                    src = data[f"{sensor}/quality/{stem}"] if k.startswith("quality_") else ref
                    row = src["methods"][k]
                    if record["top1"] != row["all"]["top1"]:
                        raise ValueError("Decision curve disagrees with raw ranking")
                    middle = next(p for p in record["points"] if p["requested_pct"] == 50)
                    for key in ("claims", "correct", "wrong", "rival"):
                        if middle[key] != row["matched_half"][key]:
                            raise ValueError("Midpoint and matched volume disagree")
                for k, item in data[f"{sensor}/drift/{stem}"].items():
                    costs = ref["methods"][k]["policy"]
                    for field, key in (
                        ("longest_wrong", "longest_wrong"),
                        ("longest_single_rival", "longest_same_rival"),
                    ):
                        if (item[field] or {}).get("seconds", 0) != costs[key]:
                            raise ValueError("Drift and policy durations disagree")
                if layout == "seven":
                    for name, regions in data[f"failures/{label}"][sensor].items():
                        for kind, region in regions.items():
                            k = "longest_wrong" if kind == "wrong" else "longest_same_rival"
                            n = ref["methods"][name]["policy"][k]
                            if (region or {}).get("seconds", 0) != n:
                                raise ValueError("Period differs from the balanced policy")
                            if region is None:
                                continue
                            for values in region["outcomes"].values():
                                for summary in values.values():
                                    if (
                                        sum(
                                            summary[x]
                                            for x in ("correct", "rival", "unknown", "unmatched")
                                        )
                                        != n
                                    ):
                                        raise ValueError("Unaccounted duration")
                                    if (
                                        sum(
                                            summary["geometry"][x]
                                            for x in ("same_view", "other_view", "no_label")
                                        )
                                        != summary["unmatched"]
                                    ):
                                        raise ValueError("Incomplete unmatched-claim diagnostic")
                if sensor == "intel" and ref["sessions"] != data["rtdetr/main/" + stem]["sessions"]:
                    raise ValueError("Different recording clocks or starts")
                if len(ref["sessions"]) > 1:
                    for method, row in ref["methods"].items():
                        a = row["all"]
                        for key in (
                            "queries",
                            "elapsed",
                            "visible",
                            "possible",
                            "top1",
                            "top3",
                            "top5",
                            "windows",
                            "intact",
                            "accepted",
                            "correct",
                            "wrong",
                            "rival",
                        ):
                            total = sum(
                                data[f"{sensor}/main/{s}_{layout}"]["methods"][method]["all"][key]
                                for s in ref["sessions"]
                            )
                            if a[key] != total:
                                raise ValueError(
                                    f"Incorrect pooled total for {stem}/{method}/{key}"
                                )
            if label in ("primary", "same_day"):
                events = data[f"{sensor}/events/events_{label}"]
                eligible = sum(c["eligible"] for c in events["sessions"].values())
                if any(v["n"] != eligible for v in events["groups"]["all"].values()):
                    raise ValueError("Event totals disagree")


def tables(data: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for path, panel in sorted(data.items()):
        parts = path.split("/")
        if len(parts) == 3 and parts[1] == "feedback":
            for strategy, group in sorted(panel.items()):
                for exclusion in ("exclude_tick", "exclude_nearby"):
                    for method, row in sorted(group[exclusion].items()):
                        a = row["all"]
                        delta = row["paired"]
                        out["feedback"].append(
                            dict(
                                detector=parts[0],
                                panel=parts[2],
                                strategy=strategy,
                                exclusion=exclusion,
                                method=method,
                                **group["reviews"],
                                elapsed=a["elapsed"],
                                visible=a["visible"],
                                top1=a["top1"],
                                top1_pct=a["top1_pct"],
                                intact10_pct=a["intact10_pct"],
                                delta_pp=delta["delta_pp"],
                                better=delta["better"],
                                worse=delta["worse"],
                                **{
                                    f"{mode}_{k}": row[mode][k]
                                    for mode in ("policy", "matched", "matched_per_query")
                                    for k in (
                                        "claims",
                                        "correct",
                                        "wrong",
                                        "rival",
                                        "longest_same_rival",
                                    )
                                },
                            )
                        )
        if len(parts) == 3 and parts[1] == "arrival":
            for recording, variants in sorted(panel["endpoints"].items()):
                for method, item in sorted(variants.items()):
                    for subset, values in sorted(item["groups"].items()):
                        out["arrivals"].append(
                            dict(
                                detector=parts[0],
                                panel=parts[2].rsplit("_", 1)[0],
                                recording=recording,
                                method=method,
                                subset=subset,
                                **values,
                                **{
                                    "mean_probability_" + key: item["mean_probability"]
                                    for key, item in sorted(
                                        panel["source_validity"][recording].items()
                                    )
                                },
                                **{
                                    k: item[k]
                                    for k in (
                                        "tracks",
                                        "observed",
                                        "terminal",
                                        "terminal_links",
                                        "ungraded_links",
                                        "brier",
                                    )
                                },
                            )
                        )
        if len(parts) == 3 and parts[1] == "selectivity":
            label, layout = parts[2].rsplit("_", 1)
            for method, row in sorted(panel.items()):
                for values in row["points"]:
                    out["selectivity"].append(
                        dict(
                            detector=parts[0],
                            panel=label,
                            layout=layout,
                            method=method,
                            elapsed=row["elapsed"],
                            visible=row["visible"],
                            **values,
                        )
                    )
        if parts[0] == "handoff":
            label, layout = parts[1].rsplit("_", 1)
            for name, group in sorted(panel["groups"].items()):
                for method, score in sorted(group["scores"].items()):
                    out["handoffs"].append(
                        dict(
                            panel=label,
                            layout=layout,
                            subset=name,
                            method=method,
                            events=group["events"],
                            participants=group["participants"],
                            **score,
                        )
                    )
        if len(parts) != 3 or parts[1] not in GROUPS:
            continue
        sensor, kind, stem = parts
        label, layout = stem.rsplit("_", 1)
        for name, item in sorted(panel["methods"].items()):
            if kind in COMPETITION and name in ("gallery10", "listwise", "association"):
                continue
            if kind == "arrival" and name in ("gallery10", "listwise", "bridge"):
                continue
            if kind == "source_robustness" and name in ("gallery10", "listwise"):
                continue
            if kind in ("quality", "projection", "transport", "continuity") and name in (
                "gallery10",
                "listwise",
                "diffusion",
            ):
                continue
            keys = dict(detector=sensor, panel=label, layout=layout, comparison=kind, method=name)
            a = item["all"]
            paired = item["paired"] or {}
            ci = paired.get("interval_pp", [None, None])
            out["rankings"].append(
                dict(
                    **keys,
                    **{
                        k: a[k]
                        for k in (
                            "queries",
                            "elapsed",
                            "visible",
                            "possible",
                            "top1",
                            "top3",
                            "top5",
                            "ceiling_pct",
                            "top1_pct",
                            "top3_pct",
                            "top5_pct",
                            "outside",
                            "elsewhere_correct",
                            "other_top1_pct",
                            "windows",
                            "intact",
                            "intact10_pct",
                            "verified",
                            "verified10_pct",
                        )
                    },
                    participants=item["participant"]["participants"],
                    macro_pct=item["participant"]["mean_pct"],
                    delta_vs_gallery_pp=paired.get("delta_pp"),
                    low_pp=ci[0],
                    high_pp=ci[1],
                    better=paired.get("better"),
                    worse=paired.get("worse"),
                )
            )
            for mode in POLICIES:
                c = item[mode]
                out["claims"].append(
                    dict(
                        **keys,
                        operating_point=mode,
                        **{
                            k: c[k]
                            for k in (
                                "elapsed",
                                "visible",
                                "claims",
                                "correct",
                                "wrong",
                                "rival",
                                "unmatched",
                                "unlabelled_claims",
                                "coverage_pct",
                                "precision_pct",
                                "f1_pct",
                                "longest_wrong",
                                "longest_same_rival",
                                "same_rival_runs",
                                "same_rival_runs_5s",
                                "same_rival_5s_seconds",
                            )
                        },
                    )
                )
            for event, report in sorted(item["events"].items()):
                out["recovery"].append(dict(**keys, event=event, **report))
    return out


def content(obj: dict) -> bytes:
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def write(folder: Path, data: dict) -> None:
    validate(data)
    folder.mkdir(exist_ok=True, parents=True)
    paths = [folder / ARCHIVE]
    with (
        paths[0].open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=6) as f,
    ):
        f.write(content(data))
    for name, rows in tables(data).items():
        path = folder / (name + ".csv")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    receipt = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (folder / "sha256.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")


def read(folder: Path = DEFAULT) -> dict:
    checks = json.loads((folder / "sha256.json").read_text())
    if set(checks) != {
        ARCHIVE,
        "rankings.csv",
        "claims.csv",
        "recovery.csv",
        "handoffs.csv",
        "selectivity.csv",
        "feedback.csv",
        "arrivals.csv",
    }:
        raise ValueError("Unexpected aggregate files")
    for name, sha in checks.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed aggregate file {name}")
    data = json.loads(gzip.decompress((folder / ARCHIVE).read_bytes()))
    validate(data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "verify", "extract"))
    parser.add_argument("--reports", type=Path, default=Path(".local/reports"))
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    a = parser.parse_args()
    if a.action == "pack":
        data = {name: json.loads((a.reports / (name + ".json")).read_text()) for name in expected()}
        write(a.archive, data)
    data = read(a.archive)
    if a.action == "extract":
        for name, report in data.items():
            p = a.reports / (name + ".json")
            p.parent.mkdir(exist_ok=True, parents=True)
            if p.exists() and json.loads(p.read_text()) != report:
                raise FileExistsError(f"A different report already exists at {p}")
            if not p.exists():
                p.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print("Verified", len(data), "aggregate panels")


if __name__ == "__main__":
    main()
