"""Generate private visual features for simulated starts, outside the inference package."""

import argparse
from collections.abc import Iterator

import numpy as np

from mtmc.dino import Encoder, read_index, resize, save_index
from mtmc.download import R
from mtmc.draws import choose, get_clicks
from mtmc.manual import decode_frame
from mtmc.scene import Seed
from mtmc.vision import verify


def index_draws(recording: str, encoder: Encoder, batch: int = 16) -> None:
    path = R / f"{recording}.draws.dino.npz"
    boxes = [(c, f, *box) for _, c, f, _, box in choose(recording)]
    rows = np.asarray(boxes, dtype=int).reshape(-1, 6)
    if path.exists():
        np.testing.assert_array_equal(rows, read_index(path)[0])
        return
    for cam in np.unique(rows[:, 0]):
        verify(f"{recording}_{cam}.avi")
    crops = (resize(decode_frame(recording, int(row[0]), int(row[1])), row[2:]) for row in rows)
    save_index(path, rows, encoder.encode(crops, batch))
    print("Indexed simulated draws", recording, len(rows), flush=True)


def draws(recording: str, *, vision: bool) -> Iterator[tuple[int, int, Seed, np.ndarray | None]]:
    selected = [(p, f, seed) for kind, p, f, seed, _ in get_clicks(recording) if kind == "rough"]
    vectors = None
    if vision:
        rows, vectors = read_index(R / f"{recording}.draws.dino.npz")
        np.testing.assert_array_equal(rows, np.array([(a.c, f, *a.box) for _, f, a in selected]))
    for i, (person, frame, seed) in enumerate(selected):
        yield person, frame, seed, None if vectors is None else vectors[i]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    ap.add_argument("--recordings", nargs="+", required=True)
    args = ap.parse_args()
    encoder = Encoder(args.device)
    for s in args.recordings:
        list(get_clicks(s))
        index_draws(s, encoder)


if __name__ == "__main__":
    main()
