"""Generate the private research memo from verified aggregate files, without footage."""

import argparse
import json
import os
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from benchmarks.archive import DEFAULT, read

INK = "#122F39"
SOFT = "#49616B"
GREEN = "#006854"
RUST = "#A43F25"
BLUE = "#365893"
RULE = "#CBDAD5"
PALE = "#EFF5F2"
WARM = "#FAEFE8"
WHITE = "#FFFFFF"
REG = "Helvetica"
BOLD = "Helvetica-Bold"
DISPLAY = "Times-Bold"
MONO = "Courier-Bold"
W, H = A4
L = 41
R = W - L
WIDTH = R - L
MAIN = "intel"
RT = "rtdetr"
SENSORS = {MAIN: "Intel", RT: "RT"}
G, LST, A = "gallery10", "listwise", "association"
LABEL = {G: "Gallery", LST: "Listwise", A: "Association"}
PANELS = {
    "primary": "006 + 007",
    "same_day": "001 + 002",
    "historical": "025 + 026",
    "stress": "024",
}
ORDER = ["historical", "stress", "same_day", "primary"]


def pct(v: float | None, digits: int = 2) -> str:
    return f"{v:.{digits}f}%" if v is not None else "–"


def num(v: int) -> str:
    return f"{v:,}"


def ratio(n: int, d: int) -> str:
    return f"{n:,}/{d:,}"


def effect(record: dict) -> str:
    lo, hi = record["interval_pp"]
    return f"{record['delta_pp']:+.2f}   [{lo:+.2f}, {hi:+.2f}]"


class Memo:
    def __init__(self, target: Path, data: dict):
        self.c = Canvas(str(target), pagesize=A4, pageCompression=1, invariant=1)
        self.c.setTitle("Following one person across gaps in camera coverage")
        self.c.setAuthor("Multi-camera tracking research")
        self.c.setSubject("Private CHIRLA study, frozen comparisons and failure analysis")
        self.c.setViewerPreference("DisplayDocTitle", "true")
        self.c.showOutline()
        self.data = data
        self.page = 0

    def group(self, sensor=MAIN, panel="primary", family="main", layout="seven"):
        return self.data[f"{sensor}/{family}/{panel}_{layout}"]

    def methods(self, *args, **kwargs):
        return self.group(*args, **kwargs)["methods"]

    def box(self, x, y, w, h, color):
        self.c.setFillColor(colors.HexColor(color))
        self.c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def line(self, x1, y1, x2, y2, color=RULE, weight=0.65):
        self.c.setStrokeColor(colors.HexColor(color))
        self.c.setLineWidth(weight)
        self.c.line(x1, H - y1, x2, H - y2)

    def text(self, x, y, value, size=10, face=REG, color=INK, *, right=False, limit=None):
        s = str(value)
        w = stringWidth(s, face, size)
        if (
            (limit is not None and w > limit + 0.1)
            or (x if right else x + w) > W - 18
            or (x - w if right else x) < 18
        ):
            raise ValueError(f"Page {self.page} line {y:.1f} too wide ({w:.1f}/{limit}) for {s}")
        if y > H - 18 or y < 18:
            raise ValueError(f"Page {self.page} line {y:.1f} outside page")
        self.c.setFont(face, size)
        self.c.setFillColor(colors.HexColor(color))
        if right:
            self.c.drawRightString(x, H - y, s)
        else:
            self.c.drawString(x, H - y, s)

    def para(
        self,
        y,
        content,
        *,
        x=L,
        width=WIDTH,
        size=10.7,
        leading=15.3,
        color=INK,
        face=REG,
        bottom=None,
    ):
        for s in simpleSplit(content, face, size, width):
            self.text(x, y, s, size, face, color, limit=width)
            y += leading
        if bottom is not None and y - leading > bottom:
            raise ValueError(
                f"Page {self.page} text at {y - leading:.1f} crosses {bottom} in {content[:47]}"
            )
        return y

    def start(self, chapter, title, lead):
        self.page += 1
        c = self.c
        tag = f"sec{self.page}"
        c.bookmarkPage(tag)
        c.addOutlineEntry(title, tag, 0)
        self.text(L, 35, "CHIRLA    /    MULTI-CAMERA TRACKING", 8.2, BOLD, GREEN)
        self.text(R, 35, chapter.upper(), 8.2, BOLD, SOFT, right=True)
        self.line(L, 48, R, 48)
        self.text(L, 84, title, 25, DISPLAY, INK, limit=WIDTH)
        self.para(107, lead, face=REG, size=11.7, leading=16.1, color=SOFT, bottom=142)

    def end(self, reference):
        self.line(L, H - 51, R, H - 51)
        self.text(L, H - 32, reference, 8.2, REG, SOFT, limit=WIDTH - 58)
        self.text(R, H - 32, f"{self.page:02d}", 9.5, MONO, GREEN, right=True)
        self.c.showPage()

    def section(self, y, title):
        self.text(L, y, title, 13.6, BOLD, GREEN, limit=WIDTH)

    def note(self, y, h, title, content, *, warning=False):
        color = RUST if warning else GREEN
        self.box(L, y, WIDTH, h, WARM if warning else PALE)
        self.box(L, y, 3, h, color)
        self.text(L + 14, y + 19, title, 10.8, BOLD, color, limit=WIDTH - 28)
        self.para(
            y + 36, content, x=L + 14, width=WIDTH - 28, size=10.1, leading=13.8, bottom=y + h - 9
        )

    def table(self, y, heads, rows, widths, *, step=21, size=9.7, first=1, highlight=()):
        scale = WIDTH / sum(widths)
        cols = [scale * w for w in widths]
        for i, values in enumerate([heads, *rows]):
            selected = (i - 1) in highlight
            if i == 0:
                self.box(L, y, WIDTH, step, INK)
            elif selected or i % 2 == 0:
                self.box(L, y, WIDTH, step, "#E2F0EB" if selected else "#F4F6F6")
            x = L
            for j, (value, w) in enumerate(zip(values, cols, strict=True)):
                align = j >= first
                self.text(
                    x + w - 6 if align else x + 6,
                    y + step / 2 + 3.2,
                    value,
                    (min(size, 8.8) if i == 0 else size),
                    BOLD if i == 0 or selected else REG,
                    WHITE if i == 0 else (GREEN if selected else INK),
                    right=align,
                    limit=w - 12,
                )
                x += w
            y += step
        self.line(L, y, R, y)
        return y

    def link(self, x, y, title, url):
        width = stringWidth(title, BOLD, 10.3)
        self.text(x, y, title, 10.3, BOLD, GREEN)
        self.line(x, y + 2, x + width, y + 2, GREEN, 0.45)
        self.c.linkURL(url, (x, H - y - 3, x + width, H - y + 10), relative=0, thickness=0)

    def cover(self):
        self.page += 1
        self.c.bookmarkPage("cover")
        self.c.addOutlineEntry("Findings", "cover", 0)
        self.box(0, 0, W, 237, INK)
        self.text(L, 41, "PRIVATE RESEARCH     /     CHIRLA", 9, BOLD, "#97D9C4")
        self.text(R, 41, "DECEMBER 2026", 8.5, BOLD, WHITE, right=True)
        self.text(L, 105, "Following one person", 36, DISPLAY, WHITE)
        self.text(L, 147, "across gaps in camera coverage", 36, DISPLAY, WHITE, limit=WIDTH)
        self.para(
            182,
            "One rough selection, seven synchronized cameras and two new test panels. "
            "How much can the route between cameras tell us when an observation goes missing?",
            size=12.3,
            leading=17,
            color="#CDE1DF",
            bottom=218,
        )
        self.text(
            L,
            274,
            "The preselected model lost 148 correct first choices.",
            18.4,
            BOLD,
            INK,
            limit=WIDTH,
        )
        self.para(
            301,
            "The historical gallery led on both recordings from a separate date. Replacing the "
            "detector at reporting times had a larger effect than changing route features. The most "
            "promising secondary method still needs a fresh test with more real camera changes.",
            size=11.4,
            leading=16.6,
            bottom=346,
        )
        self.section(378, "Correct first choice on 5,553 labelled query-seconds")
        y = 405
        for d, k, color in [
            (MAIN, G, SOFT),
            (MAIN, LST, RUST),
            (RT, G, SOFT),
            (RT, LST, BLUE),
            (RT, A, GREEN),
        ]:
            a = self.methods(d)[k]["all"]
            self.text(L, y, SENSORS[d] + "  /  " + LABEL[k], 10.5, BOLD, INK, limit=120)
            self.box(L + 126, y - 10, 276, 10, PALE)
            self.box(L + 126, y - 10, 276 * a["top1_pct"] / 100, 10, color)
            self.text(R - 49, y, pct(a["top1_pct"]), 11, BOLD, color, right=True)
            self.text(R, y, num(a["top1"]), 9.5, REG, SOFT, right=True)
            y += 27
        self.para(
            549,
            "Each bar runs from zero to 100%. RT uses RT-DETRv2 at 1 Hz while retaining Intel at the "
            "nine intermediate motion ticks each second. The last three comparisons are secondary.",
            size=9.6,
            leading=13.6,
            color=SOFT,
            bottom=572,
        )
        self.note(
            601,
            82,
            "The risk behind the average",
            "With more starting views, RT association followed a rival for 281 consecutive seconds "
            "on the stress recording, even with a correct measurement available throughout. RT "
            "listwise passed its strict threshold on all 201 seconds of a separate identity error.",
            warning=True,
        )
        self.para(
            719,
            "The study evaluates private, consented research footage. One-box retrieval can use the "
            "whole clip, including future observations. A separate prefix replay examines what was "
            "available at the time. Neither experiment establishes full-day reliability.",
            size=10.6,
            leading=15.3,
            bottom=772,
        )
        self.end(
            "Independent research study    /    One site    /    Anonymous benchmark keys only"
        )

    def study(self):
        self.start(
            "01   /   Evidence",
            "One site, ten synchronized recordings",
            "Holding out whole recordings protects against frame leakage. Many of the same "
            "participants reappear, and the two primary clips are minutes apart on a single date.",
        )
        self.section(166, "Where each recording enters the comparison")
        self.table(
            182,
            ["Sessions", "Role", "Clock at 1 Hz", "What the data can establish"],
            [
                ["000, 004", "Training", "296 + 285", "Fit visual and spatial correspondence"],
                ["020", "Development", "464", "Choose rankings and return policies"],
                ["025, 026", "Historical", "269 + 258", "Reproduce the original 48 rough starts"],
                ["024", "Stress", "566", "Check the longest previously seen clip"],
                ["001, 002", "Same day", "130 + 112", "New recordings on the date of 000"],
                ["006, 007", "Primary", "208 + 250", "New date outside the original six clips"],
            ],
            [72, 90, 85, 266],
            first=4,
            step=23,
            highlight=(5,),
        )
        self.para(
            365,
            "All cameras in a session stay together. The numbers above are report counts on "
            "the common seven-view clock. The primary 458 seconds yield 6,093 non-seed "
            "query-seconds across 27 starts. Overlapping searches reuse the same physical events.",
            bottom=405,
        )
        self.section(437, "Clock and label audit")
        self.para(
            460,
            "The V2 inventory pairs 70 videos and label files. FFprobe counted 596,345 decoded "
            "frames. The audit found 963,554 boxes and checked 1,296 official tracking CSV references "
            "against the named camera, timestamp, frame and target. The custom split here differs "
            "from the official CHIRLA tracking split.",
            bottom=513,
        )
        self.para(
            537,
            "One camera in 000 has a filename one second earlier. Scores use frame-relative time "
            "and include a shifted training control. Frame counts and timestamps cannot certify "
            "sub-frame synchronization. The decoder reported errors in camera 4 of both primary "
            "clips. Both streams were retained and neither carried any target labels.",
            bottom=594,
        )
        self.note(
            619,
            97,
            "A small and partly recurring sample",
            "The paper reports 22 people. These files contain 21 distinct numerical keys. Six of seven "
            "keys on the primary date appeared during fitting or calibration. Five have eligible starts "
            "under the original generator. The only unseen key contributes three starts and 369 "
            "labelled query-seconds. The sample cannot test generalization to a new site.",
        )
        self.para(
            742,
            "The cameras share a 30 fps nominal clock. Report t uses frame 30t + 1. Each seed uses its "
            "actual off-grid frame and suppresses the nearest report across all cameras.",
            size=9.8,
            color=SOFT,
            leading=13.8,
            bottom=771,
        )
        self.end(
            "Audit trail    /    data/README.md    /    benchmarks/results/corpus.json and coverage.json"
        )

    def replay(self):
        self.start(
            "02   /   Replication",
            "What reproduced from the handover",
            "The original archive and the reorganized package ran against the same Mac extraction. "
            "The local baseline preserves the original method. Hardware and decoding differences "
            "can change the measurements supplied to it.",
        )
        self.section(162, "Seven cameras, 48 rough selections in 025 and 026")
        replay = Path("benchmarks/results/replay")
        original = json.loads((replay / "differences.json").read_text())
        rows = []
        for k, title in [
            ("cosine", "Single crop"),
            ("prior", "1 Hz graph"),
            ("gallery5", "5 Hz gallery"),
            (G, "10 Hz gallery"),
            ("consensus", "Consensus"),
            ("reranked", "Reranked"),
        ]:
            v = original["seven_draw"][k]
            rows.append(
                [
                    title,
                    *[pct(float(a), 3) for a in v["top1_pct"]],
                    *[num(int(a)) for a in v["top1"]],
                ]
            )
        self.table(
            178,
            ["Method", "Published", "Mac replay", "Published hits", "Mac hits"],
            rows,
            [126, 86, 92, 113, 96],
            step=22,
            highlight=(3,),
        )
        self.para(
            355,
            "Both runs counted 10,932 labelled seconds. The number with a matching proposal "
            "changed from 9,566 to 9,557. The 10 Hz gallery still led and its longest rival "
            "run was 106 seconds in each run. The rates above are for ranking before abstention.",
            bottom=403,
        )
        self.section(441, "Why the original aggregates differ")
        self.para(
            465,
            "Across 284 searches and 91,314 elapsed query-seconds, all 168 summary rows changed "
            "in at least one field. Eligible detector clicks increased from 41 to 42 in the pooled "
            "seven-camera subset. A success-only click rate therefore changes its denominator. "
            "The original feature cache was unavailable, so no single cause can be assigned.",
            bottom=530,
        )
        self.note(
            550,
            109,
            "How the software comparison was checked",
            "Using the same extraction, the package and original code agreed on choices across "
            "120 rough searches and 38,694 elapsed query-seconds over six scoring methods. The "
            "largest absolute score discrepancy was below 0.00000003. The original 11 tests passed. "
            "The source archive remains private and the imported baseline is tagged baseline-v2.",
        )
        self.para(
            691,
            "Independent refitting verified all 65 frozen parameter files. Of these, 55 matched byte "
            "for byte. Ten JSON files reflect an explicit Intel detector default and its updated "
            "digest. The numerical parameters and policy cutoffs matched exactly.",
            bottom=755,
        )
        self.end(
            "Evidence    /    benchmarks/results/replay    /    benchmarks/results/refit.json    /    docs/reproduction.md"
        )

    def design(self):
        self.start(
            "03   /   Method",
            "Keep a missing observation unknown",
            "Start with one rough rectangle. At each second rank measured boxes, then decide "
            "whether to return the first one. A plausible route through a blind spot gives no location credit.",
        )
        self.section(162, "From a selection to a reported box")
        entries = [
            (
                "01",
                "Measure",
                "Run local motion at 10 Hz. Score boxes at 1 Hz. Preserve the original "
                "crop, the exact seed frame, the local track hypotheses and every eligible candidate.",
            ),
            (
                "02",
                "Link",
                "Learn correspondence from pairs up to nine seconds apart. Pool scarce "
                "camera, lag and position counts toward room and distance averages. A no-match alternative "
                "stays available. Simultaneous cameras can both contribute.",
            ),
            (
                "03",
                "Rank",
                "The listwise model learns which local, distant, appearance and competing-box "
                "signals favor a match at the same instant. The association alternative uses a tree model "
                "with soft neighbor evidence and an appearance bank excluding the current track.",
            ),
            (
                "04",
                "Decide",
                "Estimate three outcomes on 020. The winner is correct, a different box "
                "could match, or no eligible detection matches. Abstention never creates a correct answer. "
                "Confidence can be wrong on another clip.",
            ),
        ]
        for i, (n, heading, body) in enumerate(entries):
            y = 193 + 73 * i
            self.line(L, y - 15, R, y - 15)
            self.text(L, y + 1, n, 10, MONO, GREEN)
            self.text(L + 30, y + 1, heading, 11, BOLD, INK)
            self.para(
                y + 1, body, x=L + 102, width=WIDTH - 102, size=10.0, leading=13.2, bottom=y + 48
            )
        self.section(492, "What a correct second means")
        self.para(
            515,
            "Labels enter evaluation after scoring. Assign predictions to labels one-to-one in each "
            "camera, maximizing the count with intersection over union of at least 0.50, then total "
            "overlap. Multiple cameras can be right, but a query gets at most one hit per instant. "
            "An unmatched box may still depict a person.",
            bottom=570,
        )
        self.table(
            597,
            ["Quantity", "Numerator", "Denominator"],
            [
                ["Top-1", "First box matches", "Every labelled non-seed tick, misses included"],
                [
                    "Intact 10 s",
                    "All ten first boxes match",
                    "All ten-tick fully labelled windows on one side",
                ],
                [
                    "Coverage",
                    "First boxes returned",
                    "All non-seed ticks including unlabelled time",
                ],
                ["Precision", "Correct returns", "Returned boxes only"],
                [
                    "Rival time",
                    "Returns on another label",
                    "Counted in seconds, separate from unmatched",
                ],
            ],
            [87, 149, 277],
            step=22,
            first=3,
            size=9.4,
        )
        self.para(
            755,
            "The task is retrospective one-person retrieval. It does not assign permanent global IDs to "
            "everyone. A top-five hit assumes a correct choice from the list.",
            size=9.5,
            color=SOFT,
            leading=13,
            bottom=777,
        )
        self.end(
            "Methods    /    docs/association.md    /    docs/study-plan.md    /    benchmarks/metrics.py"
        )

    def primary(self):
        self.start(
            "04   /   Primary test",
            "The historical gain did not transfer",
            "The locked hypothesis required higher pooled top-1 on 006 and 007 with identical Intel "
            "measurements. Listwise lost on each clip. The pooled difference was -2.665 percentage points.",
        )
        self.section(160, "First-choice accuracy on fixed inputs")
        rows = []
        for key in ("historical", "001", "002", "same_day", "006", "007", "primary"):
            m = self.methods(MAIN, key)
            g, ranking = m[G]["all"], m[LST]["all"]
            rows.append(
                [
                    PANELS.get(key, key),
                    num(g["queries"]),
                    num(g["visible"]),
                    pct(g["top1_pct"]),
                    pct(ranking["top1_pct"]),
                    effect(m[LST]["paired"]),
                ]
            )
        self.table(
            174,
            ["Session", "Starts", "Labelled", "Gallery", "Listwise", "Change and 95% range, pp"],
            rows,
            [77, 50, 62, 67, 64, 193],
            step=22.2,
            highlight=(3, 6),
        )
        self.para(
            373,
            "The ranges resample entire participant keys in pairs 10,000 times using seed 5621. "
            "Only five keys enter the primary row. This describes sensitivity to those people. "
            "It cannot quantify between-date or between-site uncertainty.",
            size=10,
            color=SOFT,
            leading=14,
            bottom=412,
        )
        self.section(444, "Where the 27 starts changed")
        m = self.methods()
        stats = []
        for k in ("cosine", "gallery5", G, LST, "diffusion", A, "trajectory"):
            a = m[k]["all"]
            stats.append(
                [
                    LABEL.get(
                        k,
                        {
                            "cosine": "Single crop",
                            "gallery5": "5 Hz gallery",
                            "diffusion": "Fixed diffusion",
                            "trajectory": "Trajectory",
                        }.get(k, k),
                    ),
                    num(a["top1"]),
                    pct(a["top1_pct"]),
                    pct(a["top3_pct"]),
                    pct(a["top5_pct"]),
                    pct(a["intact10_pct"]),
                    pct(m[k]["participant"]["mean_pct"]),
                ]
            )
        self.table(
            460,
            ["Method", "First", "Top-1", "Top-3", "Top-5", "Intact 10 s", "Key mean"],
            stats,
            [110, 52, 63, 63, 63, 83, 79],
            step=21.5,
            highlight=(2, 3),
        )
        self.para(
            653,
            "The gallery preserved 2,043 of 4,876 fully labelled ten-second windows. Listwise "
            "preserved 1,896. Key mean weights each benchmark participant equally.",
            size=9.9,
            color=SOFT,
            leading=14,
            bottom=674,
        )
        self.note(
            700,
            71,
            "Five starts improved, sixteen worsened and six tied.",
            "Neither the point estimate nor its resampling range can identify a population effect. "
            "The point estimate fails the predeclared test. Secondary results remain separate.",
            warning=True,
        )
        self.end(
            "Lock    /    study-v1-lock    /    docs/decision.md    /    rankings.csv, seven cameras, main"
        )

    def detector(self):
        self.start(
            "05   /   Measurements",
            "What the detector changed",
            "In the primary comparison a correct measurement was available on 4,390 of 5,553 "
            "labelled seconds. With the RT-DETRv2 overlay that rose to 5,484, or 98.76%.",
        )
        self.section(159, "Change the report measurements, hold the gallery fixed")
        z = self.data["paired/primary_seven"]["strata"][G]
        data = []
        for k, label in (
            ("shared", "Both detectors"),
            ("gained", "RT only"),
            ("lost", "Intel only"),
            ("neither", "Neither detector"),
            ("all", "All labelled ticks"),
        ):
            a = z[k]
            data.append(
                [label, *[num(a[f]) for f in ("seconds", "intel", "rtdetr", "gains", "losses")]]
            )
        self.table(
            177,
            ["Match available", "Seconds", "Intel first", "RT first", "Gained", "Lost"],
            data,
            [133, 79, 80, 76, 77, 68],
            step=22.6,
            highlight=(4,),
        )
        self.para(
            336,
            "Of 1,049 net additional first choices, 934 came from seconds with a newly eligible "
            "box. On shared seconds there were 475 gains and 359 losses. The change includes localization, "
            "distractors and different crops. The paired gallery gain of 18.891 points has a wide "
            "participant range from -0.310 to +41.141.",
            bottom=394,
        )
        self.section(422, "Regrade the same rankings at different overlap thresholds")
        data = []
        for d in SENSORS:
            metrics = self.data[f"{d}/diagnostics/primary"]["localization"]["seven"]
            for k in (G, LST):
                g = metrics[k]["grading"]
                data.append(
                    [
                        SENSORS[d] + "  /  " + LABEL[k],
                        *[pct(g[s]["top1_pct"]) for s in ("30", "50", "70")],
                        num(g["50"]["unmatched"]),
                    ]
                )
        self.table(
            440,
            ["Detector and method", "IoU 0.30", "IoU 0.50", "IoU 0.70", "Unmatched at 0.50"],
            data,
            [154, 72, 72, 72, 143],
            step=22.7,
        )
        self.para(
            576,
            "The scoring rule remains 0.50. Lower overlap can admit a box that includes a neighbor. "
            "Unmatched counts above refer only to returned boxes at each method’s balanced cutoff.",
            size=9.8,
            leading=14,
            color=SOFT,
            bottom=603,
        )
        self.note(
            621,
            93,
            "Separate a change in measurements from a change in ranking",
            "With RT inputs, gallery reached 77.778%, listwise 78.678% and association 84.909%. "
            "The last gained 7.131 points on the RT gallery, with a paired range of +1.605 to +13.875. "
            "It used the same report candidates and starts. The learned models were fitted separately "
            "for each detector. This exploratory result needs another test.",
        )
        rt = self.methods(RT)
        ref = rt[G]["policy"]
        alt = rt[A]["matched"]
        by_start = rt[A]["matched_per_query"]
        self.para(
            739,
            f"At {num(ref['claims'])} returns on the RT inputs, gallery had {num(ref['correct'])} correct and "
            f"{num(ref['rival'])} rival seconds. Matching its volume retrospectively, association had "
            f"{num(alt['correct'])} correct and {num(alt['rival'])} rival seconds. Matching within each "
            f"start instead gave {num(by_start['correct'])} correct and {num(by_start['rival'])} rival seconds.",
            size=9.6,
            color=SOFT,
            leading=13,
            bottom=771,
        )
        self.end(
            "Evidence    /    paired/primary_seven    /    diagnostics/primary    /    docs/appearance.md"
        )

    def routes(self):
        self.start(
            "06   /   Topology",
            "A likely destination is only one clue",
            "Route information predicts a destination better when a departure is already known. A search "
            "must also recognize that a departure happened and choose the correct measured person.",
        )
        self.section(159, "Next camera given the last labelled box and a later return")
        data = []
        for p, label in (("development", "020"), *((p, PANELS[p]) for p in ORDER)):
            item = self.data[f"handoff/{p}_seven"]["groups"]["all"]
            data.append(
                [
                    label,
                    item["events"],
                    item["participants"],
                    *[
                        pct(item["scores"][k]["top1_pct"], 1)
                        for k in ("frequency", "pair", "location", "movement")
                    ],
                ]
            )
        self.table(
            175,
            ["Sessions", "Events", "Keys", "Frequency", "Pair", "Position", "Motion"],
            data,
            [81, 55, 48, 86, 64, 85, 94],
            step=21.7,
            highlight=(4,),
        )
        self.para(
            326,
            "A change means disjoint consecutive camera sets or a sighting after at least one blank "
            "tick. The destination can be the same camera. Position adds continuous exit-box geometry "
            "to pair preferences. Motion uses the previous report if present. No true lag is supplied here.",
            size=10.2,
            leading=14,
            bottom=376,
        )
        self.section(400, "Effect on actual search with the same candidate boxes")
        data = []
        for d in SENSORS:
            panel = self.group(d)
            for k, generic, permuted in (
                (G, "generic", None),
                (LST, "listwise_generic", "listwise_permuted"),
                (A, "association_generic", "permuted"),
            ):
                m = panel["methods"]

                def rate(name, m=m):
                    return pct(m[name]["all"]["top1_pct"], 3) if name else "–"

                diff = panel["comparisons"][k + "_minus_" + generic]
                data.append(
                    [
                        f"{SENSORS[d]}  /  {LABEL[k]}",
                        rate(k),
                        rate(generic),
                        rate(permuted),
                        f"{diff['delta_pp']:+.3f}",
                    ]
                )
        self.table(
            416,
            ["006 + 007", "Real", "Removed", "Shuffled", "Real - removed, pp"],
            data,
            [132, 78, 82, 79, 142],
            step=20.6,
        )
        self.para(
            582,
            "Generic links retain motion and appearance. The shuffle changes only camera lookup "
            "keys. The gallery has no shuffled variant. Listwise gained 0.396 points on Intel, compared "
            "with its own generic control. Only two of the 13 primary handoffs changed to a disjoint view.",
            size=10.1,
            leading=14,
            bottom=634,
        )
        self.note(
            654,
            109,
            "A fragment boundary is often missing",
            "On 006/007, 48 Intel fragment ends had a later matching observation. Only 18 could "
            "link to a new fragment starting at that next sighting. The soft assignment placed a valid "
            "successor first in 16 of 18 cases, versus 15 without its extra route terms. Full retrieval "
            "reached 56.762%, compared with 56.798% for the generic endpoint model. Both keep the "
            "original short-range graph. A high conditional link score hides the other 30 cases.",
        )
        self.end(
            "Evidence    /    handoffs.csv    /    transport/primary_seven    /    docs/handoffs.md"
        )

    def arrivals(self):
        self.start(
            "07   /   Next observation",
            "A better link can still make a worse search",
            "A local track can end while the same person is already visible in another camera. We "
            "tested whether a model should wait, link to a fresh track or join one in progress. These "
            "experiments use previously seen recordings only.",
        )
        self.section(163, "Exact next observation after a labelled track ends")
        data = []
        retrieval = []
        for d in SENSORS:
            for p in ("historical", "stress"):
                detail = self.group(d, p, "arrival")
                label = f"{SENSORS[d]}  /  {PANELS[p]}"

                def successes(k, g, detail=detail):
                    entries = [z[k]["groups"][g] for z in detail["endpoints"].values()]
                    return ratio(sum(z["top1"] for z in entries), sum(z["ends"] for z in entries))

                data.append(
                    [
                        label,
                        successes("starts_only", "all"),
                        successes("arrival", "all"),
                        successes("starts_only", "two_missing"),
                        successes("arrival", "two_missing"),
                    ]
                )
                retrieval.append(
                    [
                        label,
                        *[
                            pct(detail["methods"][k]["all"]["top1_pct"])
                            for k in (
                                LST,
                                "arrival",
                                "arrival_local",
                                "arrival_weighted",
                                "arrival_local_weighted",
                            )
                        ],
                    ]
                )
        self.table(
            178,
            ["Seen recordings", "Starts", "Any box", "Gap / starts", "Gap / any box"],
            data,
            [139, 76, 80, 103, 115],
            step=22,
        )
        self.para(
            313,
            "Each row counts the first correct choice among ends with a later measured match. Both "
            "columns use the same fitted scores. The first permits only new local tracks. The second "
            "allows any later box. A gap here means at least two missing reports for that person. "
            "The broader search loses on all four gap subsets.",
            bottom=376,
        )
        self.section(405, "Effect on the full query, top-1 on labelled seconds")
        self.table(
            421,
            ["Seen recordings", "Listwise", "All paths", "Direct", "Weighted", "Both"],
            retrieval,
            [133, 76, 80, 69, 80, 75],
            step=22,
        )
        self.para(
            556,
            "The new links change how a track borrows visual evidence. Direct uses immediate links "
            "only. Weighted scales the evidence by how likely the source box is to match any label. "
            "Both applies the two changes together. The reference is the original listwise model. "
            "No held-out recording was reopened for this experiment.",
            bottom=614,
        )
        self.note(
            643,
            121,
            "Unverified links can spread a wrong appearance",
            "The model learned from matched sources. Yet in the historical Intel sample it preferred "
            "a specific future box over no return for 358 of 377 unmatched sources. Direct, weighted "
            "links improved top-1 to 72.87% there. On 024 the same change scored 50.48%, below the "
            "original 51.71%. We kept these variants as diagnostics. An unmatched source can be "
            "a real person outside the benchmark labels.",
            warning=True,
        )
        self.end(
            "Evidence    /    arrivals.csv    /    rankings.csv    /    docs/next-observation.md"
        )

    def recovery(self):
        self.start(
            "08   /   Recovery",
            "A return and a correction are different",
            "Walk away from each seed separately in both directions. Count only complete five-report "
            "windows. The data below describe retrospective search on 006 and 007.",
        )
        self.section(162, "First label after at least two blank seconds")
        tables = []
        for event in ("gap", "own_mistake"):
            rows = []
            for d in SENSORS:
                methods = self.methods(d)
                for k in (G, LST, A):
                    a = methods[k]["events"][event]
                    rows.append(
                        [
                            SENSORS[d] + "  /  " + LABEL[k],
                            *[
                                a[name]
                                for name in (
                                    "episodes",
                                    "visible",
                                    "possible",
                                    "top1_5",
                                    "top5_5",
                                    "accepted_5",
                                    "stable_2",
                                )
                            ],
                        ]
                    )
            tables.append(rows)
        headers = ["Search", "Cases", "Label", "Box", "First", "Top 5", "Returned", "Stable"]
        widths = [139, 53, 50, 44, 47, 50, 73, 57]
        self.table(177, headers, tables[0], widths, step=20.3)
        self.section(351, "Five reports after each method’s first accepted rival in a run")
        self.table(367, headers, tables[1], widths, step=20.3)
        self.para(
            532,
            "Label and Box count windows with at least one target label and an eligible detection, "
            "respectively. First and Top 5 count at least one raw hit. Returned needs a correct accepted "
            "box. Stable requires two consecutive correct returns. Different policies create different "
            "sets of mistake windows. RT association returned nothing over its two follow-ups.",
            size=10.1,
            leading=14,
            bottom=591,
        )
        self.section(615, "Hold the mistake windows fixed as well")
        self.para(
            637,
            "On the same 46 Intel gallery errors, gallery versus listwise made a correct return in "
            "21 versus 23 windows. The 230 follow-up ticks contained 182 versus 171 claims and 61 versus "
            "43 rival seconds. Listwise may have avoided the original error. On the 12 RT gallery errors, "
            "the respective correct-return counts were zero and one.",
            bottom=690,
        )
        self.note(
            700,
            77,
            "Earlier click results use a different denominator",
            "The prior successful-click experiment reported 85.2% over 182 ordinary returns, but "
            "only 1/15 first-choice and 8/15 top-five recoveries after mistakes. Eight windows had "
            "a target label. The rough-start study above retains detector misses.",
            warning=True,
        )
        self.end(
            "Evidence    /    recovery.csv    /    gap, mistake and own_mistake    /    docs/study-plan.md"
        )

    def outages(self):
        self.start(
            "09   /   Missing observations",
            "Separate occlusion from loss of coverage",
            "Many labelled interruptions affect just one view. The two comparisons below isolate "
            "the author-defined events and the loss of all measured evidence across cameras.",
        )
        self.section(160, "Author-defined interruptions on 006 and 007")
        rows = []
        for d in SENSORS:
            z = self.data[d + "/events/events_primary"]["groups"]["all"]
            for k in (G, LST, A):
                a = z[k]
                rows.append(
                    [
                        SENSORS[d] + "  /  " + LABEL[k],
                        *[
                            a[f]
                            for f in (
                                "n",
                                "top1_5",
                                "top5_5",
                                "accepted_5",
                                "stable_2",
                                "claims",
                                "rival",
                            )
                        ],
                    ]
                )
        self.table(
            176,
            ["Search", "Cases", "First", "Top 5", "Returned", "Stable", "Claims", "Rival s"],
            rows,
            [132, 50, 47, 50, 70, 55, 55, 54],
            step=19.8,
        )
        self.para(
            335,
            "Initialize with the exact box before an interruption. From the first non-seed report "
            "at or after its labelled end, 44 of 51 events gave five full ticks. Four keys supplied all "
            "44. Only four events had no other target view during the gap. The final columns count "
            "seconds in 220 follow-up ticks. RT association had 36 raw recoveries but only 21 accepted.",
            size=10,
            leading=14.2,
            bottom=393,
        )
        self.section(418, "Remove the same three blocks from all seven cameras")
        rows = []
        for width in (5, 20):
            for d in SENSORS:
                z = self.data[f"{d}/outages/primary_outage_{width}"]["methods"]
                for k in (G, LST, A):
                    b = z[k]["crossing"]
                    c, a = b["continuous"], b["removed"]
                    paired = [
                        f"{c[f]} / {a[f]}" for f in ("top1_5", "accepted_5", "stable_2", "rival")
                    ]
                    rows.append(
                        [
                            f"{width}s    {SENSORS[d]}  /  {LABEL[k]}",
                            a["episodes"],
                            a["possible"],
                            *paired,
                        ]
                    )
        self.table(
            434,
            ["Width and search", "Cases", "Box", "First", "Returned", "Stable", "Rival s"],
            rows,
            [164, 49, 42, 62, 74, 63, 59],
            step=17.3,
            size=9.2,
        )
        self.para(
            678,
            "Pairs show full / removed observations on the exact same five reports beyond the "
            "nearest gap in each direction. Skip starts inside removed blocks. Rebuild motion tracks "
            "and graphs in an isolated process. A gap contains no returned box. Association is a "
            "post hoc check. The imagery is real and the measurement outages are imposed.",
            size=10.2,
            leading=14.1,
            bottom=727,
        )
        self.para(
            754,
            "Across all recordings, 483 of 941 author events lasted under one second. In 609, another "
            "camera had the target labelled throughout. These events cannot model a full blind interval.",
            size=9.6,
            leading=13.0,
            color=SOFT,
            bottom=777,
        )
        self.end(
            "Evidence    /    events/events_primary    /    outages/primary_outage_5 and primary_outage_20"
        )

    def policy(self):
        self.start(
            "10   /   Decision quality",
            "Count every claim, including wrong ones",
            "A method can avoid errors by returning very little. Compare the actual balanced policies, "
            "then give each model the same total number of claims. Both views matter.",
        )
        self.section(156, "Balanced policies on 6,093 elapsed query-seconds")
        data = []
        groups = [(d, k) for d in SENSORS for k in (G, LST, A)]
        for d, k in groups:
            a = self.methods(d)[k]["policy"]
            data.append(
                [
                    SENSORS[d] + "  /  " + LABEL[k],
                    num(a["claims"]),
                    pct(a["coverage_pct"], 1),
                    num(a["correct"]),
                    num(a["wrong"]),
                    num(a["rival"]),
                    pct(a["precision_pct"], 1),
                ]
            )
        self.table(
            172,
            ["Search", "Claims", "Coverage", "Correct", "Wrong", "Rival s", "Precision"],
            data,
            [125, 59, 70, 63, 59, 62, 75],
            step=19.7,
            highlight=(5,),
        )
        self.para(
            330,
            "Wrong includes rivals and unmatched boxes. Precision counts only returned boxes. "
            "Coverage includes unlabelled instants. The two detectors generate different proposals.",
            size=9.7,
            color=SOFT,
            leading=13.4,
            bottom=350,
        )
        self.section(377, "Retrospective precision as the number of returns increases")
        left, right, top, bottom = L + 33, R - 16, 406, 524
        for level in range(50, 101, 10):
            y = bottom - (bottom - top) * (level - 50) / 50
            self.line(left, y, right, y)
            self.text(left - 7, y + 3, f"{level}%", 8.1, REG, SOFT, right=True)
        for level in range(0, 101, 20):
            x = left + (right - left) * level / 100
            self.text(x + 7, bottom + 14, f"{level}%", 8.1, REG, SOFT, right=True)
        curves = [(MAIN, G, SOFT), (RT, G, RUST), (RT, LST, BLUE), (RT, A, GREEN)]
        for i, (d, k, color) in enumerate(curves):
            items = self.data[d + "/selectivity/primary_seven"][k]["points"]
            points = [
                (
                    left + (right - left) * a["coverage_pct"] / 100,
                    bottom - (bottom - top) * (a["precision_pct"] - 50) / 50,
                )
                for a in items
            ]
            if k == LST:
                self.c.setDash([4, 2])
            for (x1, y1), (x2, y2) in zip(points[:-1], points[1:], strict=True):
                self.line(x1, y1, x2, y2, color, 1.7)
            self.c.setDash()
            for x, y in points:
                self.c.setFillColor(colors.HexColor(color))
                self.c.circle(x, H - y, 1.75, stroke=0, fill=1)
            x = L + 132 * i
            self.box(x, 555, 10, 3.3, color)
            self.text(x + 15, 560, SENSORS[d] + "  /  " + LABEL[k], 9, BOLD, color, limit=105)
        self.para(
            580,
            "Horizontal axis shows coverage of elapsed ticks. Sort each entire panel by decision score. "
            "The curve cannot set a live cutoff. The vertical axis begins at 50% precision.",
            size=9.5,
            leading=13.1,
            color=SOFT,
            bottom=601,
        )
        self.section(624, "At exactly 3,953 claims")
        b = self.data["paired/primary_seven"]["costs"]
        data = []
        for d, k in [groups[0], groups[1], *groups[3:]]:
            x, y = (b[d][k][mode] for mode in ("global_budget", "per_start"))
            data.append(
                [
                    SENSORS[d] + "  /  " + LABEL[k],
                    num(x["correct"]),
                    x["rival"],
                    num(y["correct"]),
                    y["rival"],
                    y["longest_same_rival"],
                ]
            )
        self.table(
            637,
            ["Search", "Pooled hits", "Rival s", "Per-start hits", "Rival s", "Longest, s"],
            data,
            [129, 80, 58, 99, 62, 85],
            step=17.4,
            size=9.2,
        )
        self.para(
            760,
            "Per-start preserves the Intel gallery’s return count for each query. Longest counts consecutive "
            "returns on one rival under that budget. The zero pooled rival count does not survive both comparisons.",
            size=9.1,
            leading=12.3,
            color=SOFT,
            bottom=779,
        )
        self.end("Evidence    /    claims.csv    /    selectivity.csv    /    paired/primary_seven")

    def failures(self):
        self.start(
            "11   /   Failure analysis",
            "Three long errors with different causes",
            "The same elapsed time can contain an unaligned crop, a convincing distractor or an unknown. "
            "Comparing the exact same intervals distinguishes these outcomes.",
        )
        self.section(161, "239 seconds   /   The ranking had no eligible target box")
        self.para(
            184,
            "The Intel listwise search returned 239 consecutive unmatched boxes. The target was labelled "
            "in the same view throughout. Median overlap was 0.425, with detected area 2.12 times the label. "
            "The RT listwise search returned 239 correct boxes on precisely those ticks. The labels cannot "
            "tell us whether the larger crops showed the intended person.",
            bottom=238,
        )
        self.line(L, 258, R, 258)
        self.section(284, "134 seconds   /   An eligible box was present throughout")
        data = []
        z = self.data["failures/primary"][RT][G]["same_rival"]["outcomes"][RT]
        for k in (G, LST, A):
            data.append(
                [
                    "RT  /  " + LABEL[k],
                    *[
                        z[k][x]
                        for x in ("possible", "top1", "correct", "rival", "unmatched", "unknown")
                    ],
                ]
            )
        self.table(
            302,
            ["Same interval", "Box", "First", "Correct", "Rival s", "Unmatched", "Unknown"],
            data,
            [121, 50, 48, 65, 61, 89, 79],
            step=22.2,
        )
        self.para(
            413,
            "Gallery stayed on one wrong identity. Association made 133 correct returns and withheld "
            "one. Listwise withheld 104 times. Avoiding the rival is different from locating the target.",
            size=10.1,
            leading=14.0,
            bottom=450,
        )
        self.line(L, 466, R, 466)
        self.section(491, "201 seconds   /   A confident mistake passed the strict cutoff")
        self.para(
            514,
            "On an additional camera-1 start, the original selection overlapped the target at IoU 0.760 "
            "and the later rival at 0.086. The median RT listwise forecast for the winner was 0.920. "
            "All 201 claims passed the strict threshold. The same wrong identity survived both route "
            "controls and the learned local continuation model.",
            bottom=570,
        )
        period = self.group(RT, "primary", "source_views")["longest_rival"][LST]
        values = [
            ("Target labelled", period["visible"]),
            ("Matching box", period["possible"]),
            ("In top five", period["outcomes"][LST]["top5"]),
            ("Ranked first", period["outcomes"][LST]["top1"]),
        ]
        for i, (label, n) in enumerate(values):
            y = 603 + 20 * i
            self.text(L, y, label, 10.1, BOLD)
            self.box(L + 104, y - 9, 311, 9, PALE)
            self.box(L + 104, y - 9, 311 * n / period["seconds"], 9, BLUE)
            self.text(R, y, ratio(n, period["seconds"]), 10, BOLD, INK, right=True)
        self.note(
            692,
            79,
            "Implication for an operator",
            "A second choice can remain useful even after a confident first-choice error. An "
            "unmatched region needs a different diagnosis. Preserve the measured alternatives, "
            "their times and the original search for review.",
            warning=True,
        )
        self.end(
            "Evidence    /    failures/primary    /    source_views/primary_seven    /    docs/source-views.md"
        )

    def robustness(self):
        self.start(
            "12   /   Generalization",
            "The choice of starting view matters",
            "The original generator samples cameras 3, 4, 6 and 7. Among those, only camera 3 carried "
            "labels on 006 and 007. Every original seven-view test on that date therefore started in one view.",
        )
        self.section(159, "Repeat the search from every eligible source camera")
        data = []
        for p in ORDER:
            for d in SENSORS:
                z = self.group(d, p, "source_views")
                ext = self.group(d, p, "source_robustness")
                a = z["methods"][G]["all"]
                ranking = z["methods"][LST]["all"]
                b = ext["methods"][A]["all"]
                data.append(
                    [
                        PANELS[p],
                        SENSORS[d],
                        a["queries"],
                        num(a["visible"]),
                        pct(a["top1_pct"]),
                        pct(ranking["top1_pct"]),
                        pct(b["top1_pct"]),
                        ext["methods"][A]["policy"]["longest_same_rival"],
                    ]
                )
        self.table(
            177,
            ["Session", "Input", "Starts", "Labels", "Gallery", "Listwise", "Assoc.*", "Rival s*"],
            data,
            [73, 46, 48, 59, 67, 69, 76, 75],
            step=21.1,
            size=9.5,
            highlight=(6, 7),
            first=2,
        )
        self.para(
            386,
            "* Association is a post hoc check of a frozen model on the same expanded starts. Rival s "
            "is its longest uninterrupted return on a single rival under the balanced policy. The other rates "
            "are first-choice accuracy over labelled non-seed seconds.",
            size=9.8,
            color=SOFT,
            leading=13.7,
            bottom=425,
        )
        self.section(449, "A sensitivity analysis on the same people and footage")
        self.para(
            473,
            "Sample one rough frame per third of each person-camera combination in each recording, "
            "when possible. This gives 651 starts. The new 81 starts on the separate date cover seven "
            "people. They include 3,984 labelled seconds without a label in the selection camera. "
            "The user can start in any one of several cameras, so this is a useful second population.",
            bottom=527,
        )
        self.para(
            552,
            "The Intel listwise difference changes from -2.665 to +1.133 percentage points. On the "
            "27 newly sampled camera-3 starts alone it is +0.432 points. The source distribution and "
            "the random frames both changed. Adding cameras alone cannot explain the reversal.",
            bottom=598,
        )
        alt = self.group(RT, "primary", "source_robustness")
        outcome = alt["longest_rival"][LST]["outcomes"][A]
        self.note(
            627,
            89,
            "Does the other ranker repair the 201-second error?",
            f"On the identical interval, RT association returned {outcome['correct']} correct, "
            f"{outcome['rival']} rival and {outcome['unmatched']} unmatched boxes. It withheld "
            f"{outcome['unknown']} times. These are the outcomes of an existing model examined after "
            "the failure was found. They cannot establish an independent improvement.",
            warning=True,
        )
        self.para(
            744,
            "An equal-camera average within each person gives 77.774% for RT gallery and 80.323% for "
            "RT listwise on the expanded separate-date set. The pooled table gives longer searches more weight.",
            size=9.6,
            leading=13.6,
            color=SOFT,
            bottom=776,
        )
        self.end("Evidence    /    source_views and source_robustness    /    docs/source-views.md")

    def competition(self):
        self.start(
            "13   /   Alternative matches",
            "When another person fits the evidence",
            "Could another person near the selection explain a later box? We let other boxes in the "
            "source view compete for matches or take no match. This analysis uses seen sessions.",
        )
        self.section(157, "First choice and rival exposure at equal return counts")
        rows = []
        for d in SENSORS:
            for p in ("historical", "stress"):
                for kind in ("competition", "competition_views"):
                    m = self.methods(d, p, kind)
                    label = PANELS[p].replace(" + ", "/")
                    row = [SENSORS[d] + "  /  " + label, m[G]["all"]["queries"]]
                    for k in ("independent", "competition", LST, "listwise_competition"):
                        row.append(
                            pct(m[k]["all"]["top1_pct"], 1) + " / " + num(m[k]["matched"]["rival"])
                        )
                    rows.append(row)
        self.table(
            173,
            ["Inputs", "Starts", "Independent", "Competing", "Listwise", "Adjusted"],
            rows,
            [93, 44, 94, 96, 93, 93],
            size=9.0,
            step=20.4,
        )
        self.para(
            380,
            "Each cell shows raw top-1 and rival seconds at the gallery’s total number of returns. "
            "Compare columns within each row. Independent and competing share learned "
            "scores. Adjusted applies the competition factor to the original listwise odds. The larger "
            "samples draw from every eligible starting camera.",
            size=10.1,
            leading=14.2,
            bottom=437,
        )
        self.section(462, "Two failures on the 150 expanded RT starts in 024")
        z = self.group(RT, "stress", "competition_views")["longest_rival"]
        data = []
        for k in (A, LST):
            item = z[k]
            for name, method in [
                (LABEL[k], k),
                ("Gallery", G),
                ("Competing", "competition"),
                ("Adjusted", "listwise_competition"),
            ]:
                q = item["outcomes"][method]
                data.append(
                    [
                        str(item["seconds"]) + " s  /  " + name,
                        item["possible"],
                        *[q[f] for f in ("top1", "correct", "rival", "unmatched", "unknown")],
                    ]
                )
        self.table(
            478,
            ["Fixed interval", "Possible", "Top-1", "Correct", "Rival", "Unmatched", "Unknown"],
            data,
            [129, 62, 59, 62, 52, 82, 67],
            size=9.3,
            step=17.0,
            highlight=(0, 4),
        )
        self.para(
            650,
            "A matching measurement existed throughout the 281-second error. The gallery recovered "
            "173 correct returns. In the other interval, the target had no label anywhere. Returning "
            "unknown there avoids an error. It cannot establish physical absence.",
            bottom=681,
            size=10.1,
            leading=14,
        )
        self.note(
            699,
            76,
            "The data still cover only three seen recordings",
            "Competition accounts for other measured boxes in the starting view. If the person "
            "causing a later error had no measurement there, the method has no direct evidence "
            "from that person. Repeated searches add no new test days.",
            warning=True,
        )
        self.end("Evidence    /    competition and competition_views    /    docs/competition.md")

    def prefix(self):
        self.start(
            "14   /   Time and cost",
            "What can be known at report time?",
            "Whole-clip search can use both sides of a gap. Prefix replay uses only observations "
            "available through each report. It still runs in batch on a previously indexed recording.",
        )
        self.section(158, "Compare only the same labelled seconds after selection")
        data = []
        for p in ORDER:
            for d in SENSORS:
                m = self.methods(d, p, "prefix")
                data.append(
                    [
                        PANELS[p],
                        SENSORS[d],
                        num(m[G]["all"]["visible"]),
                        *[
                            pct(m[k]["all"]["top1_pct"])
                            for k in ("filter", "prefix_listwise", G, LST)
                        ],
                    ]
                )
        self.table(
            175,
            ["Session", "Input", "Labelled", "Filter", "Prefix rank", "Gallery*", "Listwise*"],
            data,
            [80, 53, 65, 64, 91, 80, 80],
            step=20.3,
            first=2,
            highlight=(6, 7),
        )
        self.para(
            380,
            "* Retrospective methods keep access to future evidence. The filter and prefix ranker "
            "have no future evidence. On the separate date, prefix listwise lost to the filter on Intel "
            "and beat it on RT. On the same-day pair the filter led on both inputs.",
            size=10.1,
            leading=14,
            bottom=422,
        )
        self.section(451, "Check by removing the future")
        self.para(
            474,
            "Truncate each primary recording at two thirds of its common clock. Rebuild local motion "
            "tokens, descriptors, neighborhoods and query updates. In 17 eligible starts and 1,300 "
            "earlier post-selection ticks per detector, both prefix scores and first choices agreed with "
            "the full replay. This check does not simulate network delays, clock drift or packet loss.",
            bottom=534,
        )
        self.section(560, "Three retrospective searches on an indexed clip")
        timing = json.loads(Path("benchmarks/results/replay/timing.json").read_text())
        items = []
        for z in timing["runs"]:
            items.append(
                [
                    ("Intel" if z["detector"] == "intel" else "RT") + "  /  " + LABEL[z["method"]],
                    *[
                        f"{z[k]:.2f} s"
                        for k in (
                            "fresh_total_seconds",
                            "prepare_seconds",
                            "reuse_query_mean_seconds",
                            "reuse_total_seconds",
                        )
                    ],
                ]
            )
        self.table(
            576,
            ["025, seven cameras", "Fresh total", "Build once", "Mean query", "Shared total"],
            items,
            [152, 85, 85, 95, 96],
            step=21.3,
        )
        self.para(
            686,
            "Each shared total includes preparation plus all three queries. Every shared result matched "
            "its fresh result. Repeating the first query also produced the same document.",
            size=10.1,
            leading=14.3,
            bottom=712,
        )
        self.para(
            739,
            "Apple M2, concurrent work and a populated measurement cache. Times exclude decoding and "
            "indexing the entire recording. Neighbor search does quadratic similarity work. Memory, "
            "latency and throughput across a full shift remain unknown.",
            size=9.7,
            leading=13,
            color=SOFT,
            bottom=774,
        )
        self.end(
            "Evidence    /    prefix comparisons    /    benchmarks/results/replay/timing.json    /    docs/search.md"
        )

    def review(self):
        self.start(
            "15   /   Optional feedback",
            "What one confirmation can change",
            "This simulation uses only the previously inspected recordings. It adds information to the query. "
            "No reviewer decided a held-out result, and no automatic system gets credit for a human choice.",
        )
        self.section(160, "One request per start, up to five suggested measurements")
        data = []
        for p in ("historical", "stress"):
            for d in SENSORS:
                item = self.data[f"{d}/feedback/{p}"]["uncertainty"]
                r = item["reviews"]
                m = item["exclude_tick"]
                data.append(
                    [
                        PANELS[p],
                        SENSORS[d],
                        r["requests"],
                        r["confirmations"],
                        r["declines"],
                        *[
                            pct(m[k]["all"]["top1_pct"])
                            for k in ("original", "confirmed", "trust_first")
                        ],
                    ]
                )
        self.table(
            177,
            ["Session", "Input", "Ask", "Yes", "Skip", "Original", "Ideal", "Auto-first"],
            data,
            [76, 55, 45, 44, 47, 80, 74, 92],
            step=22.6,
            first=2,
        )
        self.para(
            311,
            "The request uses the estimated probability that a different candidate could match. "
            "An ideal reviewer takes the first correct suggestion or declines. Auto-first accepts "
            "the top option regardless. A confirmed selection restarts retrieval. The combined rank "
            "averages the two log odds. All comparisons omit the requested second, even on decline.",
            bottom=367,
        )
        self.section(394, "Historical Intel searches at a common number of returns")
        m = self.data["intel/feedback/historical"]["uncertainty"]["exclude_tick"]
        rows = []
        for k, name in [
            ("original", "Original"),
            ("confirmed", "Ideal, pooled"),
            ("replace", "Ideal, new box only"),
            ("trust_first", "Automatic first"),
            ("adverse", "Adverse choice"),
        ]:
            a = m[k]
            c = a["matched"]
            rows.append(
                [
                    name,
                    pct(a["all"]["top1_pct"]),
                    num(c["claims"]),
                    num(c["correct"]),
                    num(c["rival"]),
                    a["paired"]["better"],
                    a["paired"]["worse"],
                ]
            )
        self.table(
            410,
            ["Response", "Top-1", "Claims", "Correct", "Rival s", "Better", "Worse"],
            rows,
            [137, 70, 64, 67, 63, 56, 56],
            step=21.4,
            highlight=(1,),
        )
        self.para(
            558,
            "Better and worse count changes in raw first-choice hits per start. Ten of the 30 ideal "
            "confirmations corrected the first choice. Five of 48 starts still worsened. The adverse "
            "control selects the first incorrect suggestion if available. It is a sensitivity check.",
            size=10.1,
            leading=14.2,
            bottom=603,
        )
        self.note(
            623,
            85,
            "A larger exclusion gives a similar historical result",
            "Removing five seconds on each side of the question as well gives 72.150% to 77.239% on "
            "10,474 labelled ticks. A random request gained 3.765 points under the single-tick "
            "exclusion. Different questions remove different ticks. There was no human usability trial.",
        )
        self.para(
            737,
            "Use the optional --offer-review and --confirm arguments with listwise. Decline by keeping "
            "the first search. Its results remain unchanged, and assisted forecasts reuse a model calibrated "
            "only for one seed.",
            size=9.6,
            leading=13.4,
            color=SOFT,
            bottom=772,
        )
        self.end(
            "Evidence    /    feedback.csv    /    docs/review-study.md    /    scripts/check_feedback.py"
        )

    def limits(self):
        self.start(
            "16   /   Decision",
            "What to carry forward",
            "Keep the historical reference. Evaluate the alternate detector with association as a candidate "
            "on a new date. Preserve a complete comparison against the same detector with the gallery.",
        )
        self.section(162, "Why a single average is unsafe")
        self.para(
            184,
            "The broader Intel sample on 024 illustrates the cost of selection. The association "
            "policy has far fewer rival seconds. Under the gallery’s claim count per start, the "
            "association model has more total rival exposure even though the longest run is shorter.",
            bottom=225,
        )
        z = self.methods(MAIN, "stress", "source_robustness")
        data = []
        for k, mode, name in [
            (G, "policy", "Gallery"),
            (A, "policy", "Association"),
            (A, "matched", "Same total"),
            (A, "matched_per_query", "Same count per start"),
        ]:
            a = z[k][mode]
            data.append(
                [
                    name,
                    *[
                        num(a[f])
                        for f in ("claims", "correct", "wrong", "rival", "longest_same_rival")
                    ],
                ]
            )
        self.table(
            247,
            ["150 starts on 024", "Claims", "Correct", "Wrong", "Rival s", "Longest rival, s"],
            data,
            [135, 69, 72, 68, 61, 108],
            step=21.7,
        )
        self.section(388, "The next evaluation should change the evidence")
        points = [
            (
                "1",
                "Record real exits and returns.",
                "Use an independent consented site or additional days "
                "with all views active, repeated visits, true departures, lookalikes and people who never "
                "return. Record clock uncertainty and unknown annotation status.",
            ),
            (
                "2",
                "Lock the operating tradeoff.",
                "Choose a tolerable wrong-person cost and coverage goal "
                "before opening the labels. Include correct ten-second runs, abstentions, rival exposure "
                "and longest failures. Evaluate at the query, person and recording levels.",
            ),
            (
                "3",
                "Separate retrieval from coverage.",
                "Mark difficult clicks and partial bodies at the "
                "actual seed frame. Preserve every attempt. Audit target presence independently of "
                "detector mAP and compare the same measurements with and without route information.",
            ),
            (
                "4",
                "Measure time as well as accuracy.",
                "Test longer recordings, memory, index cost, query "
                "latency and streaming delays. Evaluate how often a real reviewer can distinguish the "
                "choices and how long that decision takes.",
            ),
        ]
        for i, (n, title, body) in enumerate(points):
            y = 418 + i * 74
            self.text(L, y, n, 11.4, MONO, GREEN)
            self.text(L + 25, y, title, 10.8, BOLD)
            self.para(
                y + 16, body, x=L + 25, width=WIDTH - 25, size=10.0, leading=13.4, bottom=y + 50
            )
        self.note(
            697,
            78,
            "What this study cannot establish",
            "There is one installation, one short primary date and essentially no evidence for new "
            "identities. The secondary and post hoc variants share data. No result certifies full-day "
            "continuity, deployment readiness or general-purpose identification.",
            warning=True,
        )
        self.end(
            "Decision record    /    docs/decision.md    /    docs/source-views.md    /    docs/results.md"
        )

    def references(self):
        self.start(
            "17   /   Reproduction",
            "Reproduce and audit the findings",
            "The private Git bundle contains the code, parameter manifests, fitted association models, "
            "tests, report source and aggregate tables. Raw videos and downloaded weights stay outside Git.",
        )
        self.section(160, "Offline audit after installing the pinned dependencies")
        self.box(L, 175, WIDTH, 104, PALE)
        lines = [
            "git clone MTMC-Research.bundle multi_camera_tracking",
            "cd multi_camera_tracking",
            "uv sync --frozen",
            "uv run --frozen python -m benchmarks.archive verify",
            "uv run --frozen python -m benchmarks.freeze verify",
            "uv run --frozen pytest -q",
        ]
        for i, s in enumerate(lines):
            self.text(L + 13, 192 + i * 14.5, s, 9.1, MONO, INK, limit=WIDTH - 27)
        self.para(
            303,
            "Read data/README.md and docs/replicate-study.md before retrieving the research inputs. "
            "The short primary replay needs 14 videos, the label inventory and the original Intel files. "
            "The full run also uses FFmpeg and ffprobe 7.1.6 and separate optional detector and encoder "
            "dependencies. See docs/search.md for the timed rectangle and optional review interface.",
            size=10.3,
            leading=14.3,
            bottom=357,
        )
        self.section(390, "Sources and prior work")
        refs = [
            (
                "CHIRLA paper",
                "https://doi.org/10.1038/s41597-025-06425-3",
                "Dominguez-Dager et al.  /  layout, synchronization, consent and labels",
            ),
            (
                "Science Data Bank V2",
                "https://doi.org/10.57760/sciencedb.20543",
                "CHIRLA research inputs, used under CC BY 4.0 with adaptations",
            ),
            (
                "Authors’ metadata",
                "https://github.com/bdager/CHIRLA/tree/ae4534fed8ac28cd7068d66f10e53aa4c672e8e5/benchmark/metadata",
                "Sequence, camera, timestamp and annotation mapping",
            ),
            (
                "Spatial-temporal Re-ID",
                "https://arxiv.org/abs/1812.03282",
                "Wang et al.  /  camera-pair timing in retrieval",
            ),
            (
                "Diffusion retrieval",
                "https://openaccess.thecvf.com/content_cvpr_2017/papers/Iscen_Efficient_Diffusion_on_CVPR_2017_paper.pdf",
                "Iscen et al.  /  appearance neighborhoods and query expansion",
            ),
            (
                "Partial matching",
                "https://arxiv.org/abs/1911.11763",
                "Sarlin et al.  /  soft assignment and unmatched endpoints",
            ),
            (
                "Global association",
                "https://openaccess.thecvf.com/content/CVPR2026/papers/Zhen_GMT_Effective_Global_Framework_for_Multi-Camera_Multi-Target_Tracking_CVPR_2026_paper.pdf",
                "Zhen et al.  /  joint cross-view alignment in overlapping scenes",
            ),
            (
                "HOTA",
                "https://arxiv.org/abs/2009.07736",
                "Luiten et al.  /  separating detection and association errors",
            ),
            (
                "RT-DETRv2",
                "https://arxiv.org/abs/2407.17140",
                "Lv et al.  /  the R18 detector intervention, COCO checkpoint",
            ),
        ]
        for i, (label, url, detail) in enumerate(refs):
            y = 418 + i * 24.0
            self.link(L, y, label, url)
            self.text(L + 139, y, detail, 9.5, REG, SOFT, limit=WIDTH - 139)
        self.para(
            650,
            "CHIRLA by Bessie Dominguez-Dager, Felix Escalona, Francisco Gomez-Donoso and Miguel "
            "Cazorla, University of Alicante. Adaptations include sampling, perturbing seed boxes, "
            "fitting associations and grading. No endorsement is implied.",
            size=9.9,
            leading=14,
            bottom=687,
        )
        self.link(L, 710, "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
        self.link(L + 108, 710, "Dataset card", "https://huggingface.co/datasets/bdager/CHIRLA")
        self.link(
            L + 221,
            710,
            "Detector revision",
            "https://huggingface.co/PekingU/rtdetr_v2_r18vd/tree/5650961749fa93567c0d46fc7f43ea4f9e914107",
        )
        self.link(
            L + 357,
            710,
            "Embedding license",
            "https://github.com/openvinotoolkit/open_model_zoo/issues/4059",
        )
        self.para(
            740,
            "The dataset card excludes nonconsensual monitoring. Keep private recordings and derived "
            "features in authorized storage. No repository license has been granted. Check component "
            "licenses separately in docs/handover/notices.md and docs/appearance.md.",
            size=9.5,
            leading=13.0,
            color=SOFT,
            bottom=775,
        )
        self.end(
            "Study guide    /    docs/replicate-study.md    /    Literature and limitations    /    docs/research.md"
        )

    def build(self):
        self.cover()
        self.study()
        self.replay()
        self.design()
        self.primary()
        self.detector()
        self.routes()
        self.arrivals()
        self.recovery()
        self.outages()
        self.policy()
        self.failures()
        self.robustness()
        self.competition()
        self.prefix()
        self.review()
        self.limits()
        self.references()
        self.c.save()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(".local/MTMC-Research.pdf"))
    args = p.parse_args()
    os.umask(0o077)
    if args.out.exists():
        p.error("Choose a new PDF path")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    memo = Memo(args.out, read(DEFAULT))
    memo.build()
    print("Wrote", memo.page, "pages to", args.out)


if __name__ == "__main__":
    main()
