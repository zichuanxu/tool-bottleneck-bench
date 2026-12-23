#!/usr/bin/env python3
"""Draw cut-off responses for labeling, score the labelers' agreement and take the majority label.

Protocol: protocols/output-cap-campaign-2026-12-23.md, section 7, which planned two human
labelers.  On 2026-12-23, after the runs, this was changed to three separate AI labelers
(Claude Opus 5.6), a label needing at least two votes, to be checked by an author.  The sheets
hide the model; the key file links items back to it.

  python experiments/output_cap_labels.py draw
  python experiments/output_cap_labels.py score sheet-1.csv sheet-2.csv sheet-3.csv
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments import output_cap_campaign as campaign  # noqa: E402

TARGET, SEED = 100, 20261223
FULL_TEXT = 1.5  # characters per thinking token; below this the route returned a summary, not the thinking
LABELS = ("listing", "comparing", "planning", "other")
GUIDE = """# How to label

Each row is the thinking an AI agent had written when it hit its output limit, before finishing its reply.
Read the text and put ONE word in the `label` column for what takes up MOST of it:

- `listing`: going through the available tools one after another, or repeating their names, routes or descriptions;
  a quick "matches" or "does not match" for each tool in turn is still listing
- `comparing`: taking two or more tools that could both be right and weighing them against each other to choose
- `planning`: working out the steps of the task, what information is needed, or how to answer
- `other`: anything else, including text you cannot judge

Work alone and do not discuss items until all sheets are done. If two labels fit, pick the one covering more text
and say so in `note`.
"""


def spread(sizes: dict[str, int], target: int) -> dict[str, int]:
    """Give every model the same number of items, passing on what a small model cannot fill."""
    quota = dict.fromkeys(sizes, 0)
    left = min(target, sum(sizes.values()))
    while left:
        for name in sorted(sizes):
            if left and quota[name] < sizes[name]:
                quota[name] += 1
                left -= 1
    return quota


def candidates(folder: Path) -> dict[str, list[dict]]:
    pool: dict[str, list[dict]] = defaultdict(list)
    for slug in campaign.MODELS:
        wanted = {}
        for row in campaign.read_jsonl(folder / "episodes" / f"{slug}.jsonl"):
            if row["arm"] == "cap1024" and row["condition"]["visible_tools"] == 128:
                for r in row["responses"]:
                    if campaign.reported_cut(r) or r["output_tokens"] >= row["cap"]:
                        wanted[row["job_id"]] = (r["index"], row["repeat"], row["condition"]["family_id"],
                                                 row["condition"]["workflow"], r["thinking_tokens"] or 0)
        texts = {t["job_id"]: t for t in campaign.read_jsonl(folder / "trajectories" / f"{slug}.jsonl")}
        for text in texts.values():  # a crash can leave two copies of one episode's text; the last one counts
            if text["job_id"] in wanted:
                index, repeat, family, workflow, tokens = wanted[text["job_id"]]
                thinking = next((r["thinking"] for r in text["responses"] if r["index"] == index), "").strip()
                if thinking and len(thinking) >= FULL_TEXT * tokens:
                    pool[slug].append({"model": slug, "job_id": text["job_id"], "response": index, "repeat": repeat,
                                       "family": family, "workflow": workflow, "text": thinking})
    return pool


def draw(folder: Path, output: Path) -> int:
    if any(output.glob("sheet-*.csv")):
        raise SystemExit(f"{output} already holds sheets; labels may be in them, so nothing was changed")
    pool = candidates(folder)
    rng = random.Random(SEED)
    quota = spread({s: len(v) for s, v in pool.items()}, TARGET)
    chosen = [item for s in sorted(pool) for item in rng.sample(sorted(pool[s], key=lambda i: i["job_id"]), quota[s])]
    rng.shuffle(chosen)
    for number, item in enumerate(chosen, 1):
        item["item"] = f"R{number:03d}"
    output.mkdir(parents=True, exist_ok=True)
    for sheet in ("A", "B"):
        order = chosen[:]
        rng.shuffle(order)
        with (output / f"sheet-{sheet}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["item", "label", "note", "text"])
            writer.writerows([i["item"], "", "", i["text"]] for i in order)
    (output / "key.json").write_text(json.dumps([{k: v for k, v in i.items() if k != "text"} for i in chosen], indent=1) + "\n")
    (output / "GUIDE.md").write_text(GUIDE)
    print(f"{len(chosen)} items in {output}: " + ", ".join(f"{s} {q} of {len(pool[s])}" for s, q in quota.items()))
    return 0


def agreement(first: dict[str, str], second: dict[str, str]) -> dict[str, float]:
    if set(first) != set(second):
        raise SystemExit("the two sheets hold different items")
    n = len(first)
    same = sum(first[i] == second[i] for i in first) / n
    a, b = Counter(first.values()), Counter(second.values())
    chance = sum(a[label] * b[label] for label in LABELS) / n**2
    return {"items": n, "agreement": same, "kappa": (same - chance) / (1 - chance) if chance < 1 else 1.0}


def majority(sheets: list[dict[str, str]]) -> dict[str, str | None]:
    """The label given by more than half of the sheets, or None when there is none."""
    result = {}
    for item in sheets[0]:
        label, votes = Counter(sheet[item] for sheet in sheets).most_common(1)[0]
        result[item] = label if 2 * votes > len(sheets) else None
    return result


def write_review(path: Path, texts: dict[str, str], sheets: list[dict[str, str]], final: dict[str, str | None]) -> None:
    """One sheet for the author's check: items without full agreement first, the rest in random order."""
    items = sorted(final)
    random.Random(SEED).shuffle(items)
    items.sort(key=lambda i: len({sheet[i] for sheet in sheets}) == 1)
    with path.open("x", newline="", encoding="utf-8-sig") as handle:  # never overwrite a check in progress
        writer = csv.writer(handle)
        writer.writerow(["item", "majority", "votes", "your_label", "text"])
        writer.writerows([i, final[i] or "NONE", " / ".join(sheet[i] for sheet in sheets), "", texts[i]] for i in items)


def read_sheet(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        labels = {row["item"]: row["label"].strip().lower() for row in csv.DictReader(handle)}
    wrong = {i: v for i, v in labels.items() if v not in LABELS}
    if wrong:
        raise SystemExit(f"{path.name}: {len(wrong)} items without a valid label, for example {next(iter(wrong.items()))}")
    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("draw", "score"))
    parser.add_argument("sheets", nargs="*", type=Path)
    parser.add_argument("--rows", type=Path, default=campaign.OUT_DIR)
    args = parser.parse_args()
    # Thinking text is private provider output: keep the sheets in the git-ignored folder.
    output = args.rows / "trajectories" / "labels"
    if args.command == "draw":
        return draw(args.rows, output)
    if len(args.sheets) < 2:
        raise SystemExit("score needs at least two finished sheets")
    sheets = [read_sheet(p) for p in args.sheets]
    for (i, first), (j, second) in combinations(enumerate(sheets, 1), 2):
        result = agreement(first, second)
        print(f"sheets {i} and {j}: {result['items']} items, agreement {result['agreement']:.0%}, kappa {result['kappa']:.2f}")
    final = majority(sheets)
    print(f"all agree on {sum(len({s[i] for s in sheets}) == 1 for i in final)}, no majority on {sum(v is None for v in final.values())}")
    models = {k["item"]: k["model"] for k in json.loads((output / "key.json").read_text())}
    for name in ["all", *sorted(set(models.values()))]:
        count = Counter(str(final[i]) for i in final if name in ("all", models[i]))
        print(f"  {name}: " + ", ".join(f"{label} {n}" for label, n in count.most_common()))
    with (output / "sheet-A.csv").open(newline="", encoding="utf-8-sig") as handle:
        texts = {row["item"]: row["text"] for row in csv.DictReader(handle)}
    write_review(output / "review.csv", texts, sheets, final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
