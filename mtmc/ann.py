import json

from .download import R

Z = {1: "O", 2: "L2", 3: "L2", 4: "L3", 5: "H", 6: "H", 7: "L1"}


def annotations(s, c):
    data = json.loads((R / f"{s}_{c}.json").read_text())
    return {int(k): [(d["id"], *d["BboxP"]) for d in people] for k, people in data.items()}
