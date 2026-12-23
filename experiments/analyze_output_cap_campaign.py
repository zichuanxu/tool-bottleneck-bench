#!/usr/bin/env python3
"""Compute the readings fixed in protocols/output-cap-campaign-2026-12-23.md (section 6).

Offline and free.  October rows are filtered to the same 144 conditions and shown
beside the new ones; the two are never pooled.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments import output_cap_campaign as campaign  # noqa: E402

SEED, DRAWS = 20261223, 10_000
CURVE_CAPS = (512, 768, 1024, 1536, 2048, 3000, 4096, 6144, 8192, 10000, 12288, 16384)
OCTOBER = {
    "completion-cap-sweep-1": ("gemini-38-flash", "qwen37-flash", "qwen38-flash", "glm-53-flash", "claude-haiku-55",
                               "gpt-6-luna"),
    "completion-cap-sweep-2": ("glm-53", "deepseek-v4-pro-0813"),
}  # the paper's panel leaves out Gemini 3.7 Flash, so it is not shown here either


# ------------------------------------------------------------------------ loading

def _compact(row: Mapping[str, Any]) -> dict[str, Any]:
    condition = row["condition"]
    responses = row.get("responses") or []
    cap = row.get("cap")
    cut = any(campaign.reported_cut(r) or r["output_tokens"] >= cap for r in responses) if cap else None
    labelled = "model_finish_length" in [str(e).split(":")[0] for e in row.get("errors") or []]
    return {
        "family": condition["family_id"], "menu": int(condition["visible_tools"]), "workflow": condition["workflow"],
        "repeat": int(row.get("repeat") or 1), "success": bool((row.get("verdict") or {}).get("verified_success")),
        "lengths": [int(r["output_tokens"]) for r in responses], "cut": labelled if cut is None else cut,
        "cut_labelled": labelled, "budget": "budget_exceeded" in (row.get("errors") or []),
        "thinking_tokens": [r.get("thinking_tokens") for r in responses],
        "tokens": int((row.get("usage") or {}).get("total_tokens") or 0),
        "output": int((row.get("usage") or {}).get("completion_tokens") or 0),
        "usd": sum(float(r["usd"]) for r in responses),
    }


def load_new(folder: Path) -> dict[tuple[str, str], list[dict]]:
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for slug in campaign.MODELS:
        seen: set[str] = set()
        for row in campaign.read_jsonl(folder / "episodes" / f"{slug}.jsonl"):
            if row["job_id"] in seen:
                raise SystemExit(f"{slug}: an episode appears twice")
            seen.add(row["job_id"])
            cells[slug, row["arm"]].append(_compact(row))
    return cells


def load_october() -> dict[tuple[str, str], list[dict]]:
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for name, slugs in OCTOBER.items():
        for repeat in (1, 2):
            for slug in slugs:
                for arm in ("cap1024", "cap16384"):
                    path = ROOT / "results/prospective-execution" / name / f"repeat-{repeat}" / f"{slug}-{arm}.jsonl"
                    for row in campaign.read_jsonl(path):
                        c = row["condition"]
                        if (c["visible_tools"] in (8, 128) and c["workflow"] in ("low", "high")
                                and c["representation"] == "raw" and row["status"] != "provider_failure"):
                            cells[slug, arm].append(_compact({**row, "repeat": repeat}))
    return cells


# ------------------------------------------------------------------------ bootstrap

class Bootstrap:
    """One set of family draws shared by every quantity, so differences are paired."""

    def __init__(self, families: Sequence[str], draws: int = DRAWS, seed: int = SEED) -> None:
        self.index = {f: i for i, f in enumerate(sorted(families))}
        n = len(self.index)
        picks = np.random.default_rng(seed).integers(0, n, size=(draws, n))
        self.weights = np.stack([np.bincount(p, minlength=n) for p in picks]).astype(float)

    def mean(self, rows: Iterable[Mapping[str, Any]], value: Callable[[Mapping[str, Any]], float]) -> "Estimate":
        total, count = np.zeros(len(self.index)), np.zeros(len(self.index))
        for row in rows:
            i = self.index[row["family"]]
            total[i] += float(value(row))
            count[i] += 1
        if not count.sum():
            return Estimate(float("nan"), np.full(len(self.weights), np.nan))
        drawn = self.weights @ count
        with np.errstate(invalid="ignore", divide="ignore"):
            return Estimate(total.sum() / count.sum(), (self.weights @ total) / drawn)


class Estimate:
    def __init__(self, point: float, draws: np.ndarray) -> None:
        self.point, self.draws = float(point), draws

    def __sub__(self, other: "Estimate") -> "Estimate":
        return Estimate(self.point - other.point, self.draws - other.draws)

    def __mul__(self, factor: float) -> "Estimate":
        return Estimate(self.point * factor, self.draws * factor)

    def exp(self) -> "Estimate":
        return Estimate(float(np.exp(self.point)), np.exp(self.draws))

    @property
    def interval(self) -> tuple[float, float]:
        low, high = np.nanpercentile(self.draws, [2.5, 97.5]) if not np.isnan(self.point) else (np.nan, np.nan)
        return float(low), float(high)

    @property
    def sign(self) -> int:
        """1 or -1 when the interval excludes zero, otherwise 0."""
        low, high = self.interval
        return 1 if low > 0 else -1 if high < 0 else 0

    def json(self, digits: int = 2) -> dict[str, Any]:
        low, high = self.interval
        return {"estimate": round(self.point, digits), "ci95": [round(low, digits), round(high, digits)]}


def average(estimates: Sequence[Estimate]) -> Estimate:
    return Estimate(float(np.mean([e.point for e in estimates])), np.mean([e.draws for e in estimates], axis=0))


# ------------------------------------------------------------------------ readings

class Readings:
    def __init__(self, new: Mapping[tuple[str, str], list[dict]], october: Mapping[tuple[str, str], list[dict]],
                 draws: int = DRAWS) -> None:
        self.new, self.october = new, october
        families = {r["family"] for rows in list(new.values()) + list(october.values()) for r in rows}
        self.boot = Bootstrap(sorted(families), draws)
        self.slugs = [s for s in campaign.MODELS if (s, "cap16384") in new]

    def score(self, slug: str, arm: str, menu: int, source: Mapping | None = None) -> Estimate:
        rows = [r for r in (self.new if source is None else source).get((slug, arm), []) if r["menu"] == menu]
        return self.boot.mean(rows, lambda r: r["success"]) * 100

    def share_cut(self, slug: str, arm: str, menu: int, key: str = "cut") -> float:
        rows = [r for r in self.new.get((slug, arm), []) if r["menu"] == menu]
        return 100 * float(np.mean([r[key] for r in rows])) if rows else float("nan")

    def predicted(self, slug: str, cap: int, menu: int, arm: str = "cap16384") -> Estimate:
        """Score at ``cap`` read from the 16,384 runs: a success counts only if no response was longer."""
        rows = [r for r in self.new.get((slug, arm), []) if r["menu"] == menu]
        return self.boot.mean(rows, lambda r: r["success"] and max(r["lengths"], default=0) <= cap) * 100

    # R1
    def ranking(self, low: str, high: str, menu: int, source: Mapping | None = None,
                slugs: Sequence[str] | None = None) -> dict[str, Any]:
        source = self.new if source is None else source
        slugs = [s for s in (self.slugs if slugs is None else slugs) if (s, low) in source and (s, high) in source]
        ranked = [s for s in slugs if self.score(s, "cap16384", 8, source).point >= 50]
        scores = {(s, a): self.score(s, a, menu, source) for s in ranked for a in (low, high)}
        reversed_pairs, sign_changes = [], []
        for a, b in combinations(ranked, 2):
            first, second = scores[a, low] - scores[b, low], scores[a, high] - scores[b, high]
            if first.point * second.point < 0:
                sign_changes.append([a, b])
            if first.sign * second.sign == -1:
                reversed_pairs.append({"pair": [a, b], low: first.json(), high: second.json()})
        shared = set.intersection(*(set(p["pair"]) for p in reversed_pairs)) if reversed_pairs else set()
        order = {a: sorted(ranked, key=lambda s: -scores[s, a].point) for a in (low, high)}
        return {"caps": [low, high], "menu": menu, "left_out": [s for s in slugs if s not in ranked],
                "pairs": len(ranked) * (len(ranked) - 1) // 2, "reversed": reversed_pairs,
                "order_changed_pairs": len(sign_changes), "model_in_every_reversal": sorted(shared), "order": order,
                "holds": len(reversed_pairs) >= 2 and not shared}

    # R2
    def cap_by_menu(self) -> dict[str, Any]:
        each = {}
        for s in self.slugs:
            if (s, "cap1024") in self.new:
                each[s] = ((self.score(s, "cap16384", 128) - self.score(s, "cap1024", 128))
                           - (self.score(s, "cap16384", 8) - self.score(s, "cap1024", 8)))
        mean = average(list(each.values()))
        return {"average": mean.json(), "models": {s: e.json() for s, e in each.items()}, "holds": mean.sign == 1}

    # R3
    def _length_ratio(self, slug: str, arm: str, measure: Callable[[list[int]], int]) -> Estimate:
        pairs: dict[tuple, dict[int, int]] = defaultdict(dict)
        for r in self.new.get((slug, arm), []):
            if r["lengths"]:
                pairs[r["family"], r["workflow"], r["repeat"]][r["menu"]] = measure(r["lengths"])
        rows = [{"family": k[0], "ratio": np.log(max(v[128], 1)) - np.log(max(v[8], 1))}
                for k, v in pairs.items() if len(v) == 2]
        return self.boot.mean(rows, lambda r: r["ratio"])

    def lengths(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, measure in (("first_response", lambda x: x[0]), ("longest_response", max)):
            each = {s: self._length_ratio(s, "cap16384", measure) for s in self.slugs}
            mean = average(list(each.values()))
            out[name] = {"average_ratio": mean.exp().json(), "holds": mean.sign == 1,
                         "models_above_one": sum(e.sign == 1 for e in each.values()),
                         "models_below_one": sum(e.sign == -1 for e in each.values()), "models": {}}
            for s, e in each.items():
                medians = {m: float(np.median([measure(r["lengths"]) for r in self.new[s, "cap16384"]
                                               if r["menu"] == m and r["lengths"]])) for m in (8, 128)}
                out[name]["models"][s] = {**e.exp().json(), "median_8": medians[8], "median_128": medians[128]}
        return out

    # R4
    def curve(self) -> dict[str, Any]:
        gaps = []
        for s in self.slugs:
            for arm, cap in (("cap1024", 1024), ("cap4096", 4096)):
                for menu in (8, 128):
                    if (s, arm) in self.new:
                        real, predicted = self.score(s, arm, menu), self.predicted(s, cap, menu)
                        gaps.append({"model": s, "cap": cap, "menu": menu, "real": round(real.point, 2),
                                     "one_run": round(predicted.point, 2), "difference": (predicted - real).json()})
        checked = [abs(g["one_run"] - g["real"]) for g in gaps if g["menu"] == 128]
        error = float(np.mean(checked)) if checked else float("nan")
        return {"mean_absolute_error_128": round(error, 2), "trusted": error <= 5.0,
                "mean_absolute_error_8": round(float(np.mean([abs(g["one_run"] - g["real"]) for g in gaps
                                                              if g["menu"] == 8] or [np.nan])), 2),
                "checks": gaps,
                "curves": {s: {str(m): [{"cap": c, **self.predicted(s, c, m).json()} for c in CURVE_CAPS]
                               for m in (8, 128)} for s in self.slugs}}

    # R5
    def thinking_off(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        slugs = [s for s in self.slugs if (s, "off1024") in self.new]
        for menu in (128, 8):
            each = {s: self.score(s, "off1024", menu) - self.score(s, "cap1024", menu) for s in slugs}
            if not each:
                return {}
            mean = average(list(each.values()))
            fell = np.mean([self.share_cut(s, "off1024", menu) - self.share_cut(s, "cap1024", menu) for s in slugs])
            out[str(menu)] = {"average_gain": mean.json(), "cut_off_change": round(float(fell), 2),
                              "holds": mean.sign == 1 and fell < 0,
                              "models": {s: {"gain": e.json(), "off_1024": round(self.score(s, "off1024", menu).point, 2),
                                             "on_1024": round(self.score(s, "cap1024", menu).point, 2),
                                             "on_16384": round(self.score(s, "cap16384", menu).point, 2),
                                             "cut_off_on": round(self.share_cut(s, "cap1024", menu), 2),
                                             "cut_off_off": round(self.share_cut(s, "off1024", menu), 2)}
                                         for s, e in each.items()}}
        return out

    # R6
    def full_menu(self) -> dict[str, Any]:
        slugs = [s for s in self.slugs if (s, "full16384") in self.new]
        if not slugs:
            return {}
        loss = {arm: {s: self.score(s, arm, 128) - self.predicted(s, 1024, 128, arm) for s in slugs}
                for arm in ("full16384", "cap16384")}
        mean = {arm: average(list(v.values())) for arm, v in loss.items()}
        return {"loss_full_menu": mean["full16384"].json(), "loss_narrowed_menu": mean["cap16384"].json(),
                "difference": (mean["full16384"] - mean["cap16384"]).json(), "holds": mean["full16384"].sign == 1,
                "models": {s: {"score_full": self.score(s, "full16384", 128).json(),
                               "score_narrowed": self.score(s, "cap16384", 128).json(),
                               "loss_full": loss["full16384"][s].json(), "loss_narrowed": loss["cap16384"][s].json(),
                               "over_token_budget": sum(r["budget"] for r in self.new[s, "full16384"])} for s in slugs}}

    # R7
    def link(self) -> dict[str, Any]:
        checks = []
        for s in ("gemini-38-flash", "gpt-6-luna"):
            for arm in ("cap1024", "cap16384"):
                for menu in (8, 128):
                    if (s, arm) not in self.new or (s, arm) not in self.october:
                        continue
                    new, old = self.score(s, arm, menu), self.score(s, arm, menu, self.october)
                    low, high = old.interval
                    if old.point == 100:  # no variation to resample: use the exact binomial lower bound
                        low = 100 * 0.025 ** (1 / sum(r["menu"] == menu for r in self.october[s, arm]))
                    checks.append({"model": s, "arm": arm, "menu": menu, "october": old.json(), "new": new.json(),
                                   "inside": low <= new.point <= high, "difference": (new - old).json()})
        return {"inside": sum(c["inside"] for c in checks), "of": len(checks),
                "repeated": len(checks) == 8 and all(c["inside"] for c in checks), "checks": checks}

    def table(self, source: Mapping | None = None) -> list[dict[str, Any]]:
        source = self.new if source is None else source
        out = []
        for (slug, arm), rows in sorted(source.items()):
            for menu in (8, 128):
                chosen = [r for r in rows if r["menu"] == menu]
                if chosen:
                    low, high = self.score(slug, arm, menu, source).interval
                    wins = sum(r["success"] for r in chosen)
                    out.append({"model": slug, "arm": arm, "menu": menu, "episodes": len(chosen),
                                "success": round(100 * wins / len(chosen), 2), "low": round(low, 2), "high": round(high, 2),
                                "cut_off": round(100 * float(np.mean([r["cut"] for r in chosen])), 2),
                                "cut_off_october_label": round(100 * float(np.mean([r["cut_labelled"] for r in chosen])), 2),
                                "over_token_budget": sum(r["budget"] for r in chosen),
                                "mean_output_tokens": round(float(np.mean([r["output"] for r in chosen])), 1),
                                "tokens_per_success": round(sum(r["tokens"] for r in chosen) / wins) if wins else None,
                                "usd": round(sum(r["usd"] for r in chosen), 4)})
        return out

    def coverage(self) -> dict[str, Any]:
        out = {}
        for slug, model in campaign.MODELS.items():
            planned = Counter(j.arm for j in campaign.jobs_for(model))
            missing = {a: planned[a] - len(self.new.get((slug, a), [])) for a in planned}
            out[slug] = {"planned": dict(planned), "missing": missing,
                         "flagged": any(missing[a] > 0.05 * planned[a] for a in planned)}
        return out

    def report(self) -> dict[str, Any]:
        coverage = self.coverage()
        october_slugs = sorted({s for s, _ in self.october})
        return {
            "schema": "bottleneckbench-output-cap-analysis-v1", "campaign": campaign.CAMPAIGN,
            "complete": all(not any(c["missing"].values()) for c in coverage.values()), "coverage": coverage,
            "R1_rankings_4096_16384_128_tools": self.ranking("cap4096", "cap16384", 128),
            "R1_beside_1024_16384_128_tools": self.ranking("cap1024", "cap16384", 128),
            "R1_beside_4096_16384_8_tools": self.ranking("cap4096", "cap16384", 8),
            "R1_beside_1024_16384_8_tools": self.ranking("cap1024", "cap16384", 8),
            "R2_cap_by_menu": self.cap_by_menu(), "R3_lengths": self.lengths(), "R4_curve": self.curve(),
            "R5_thinking_off": self.thinking_off(), "R6_full_menu": self.full_menu(), "R7_october_link": self.link(),
            "october_same_conditions": {
                "table": self.table(self.october),
                "rankings_1024_16384_128_tools": self.ranking("cap1024", "cap16384", 128, self.october, october_slugs)},
            "table": self.table(), "bootstrap": {"draws": len(self.boot.weights), "seed": SEED, "unit": "task family"},
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, default=campaign.OUT_DIR)
    parser.add_argument("--output", type=Path, default=campaign.OUT_DIR / "analysis")
    args = parser.parse_args()
    report = Readings(load_new(args.rows), load_october()).report()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "readings.json").write_text(json.dumps(report, indent=1, default=lambda v: v.item()) + "\n")
    with (args.output / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["table"][0]))
        writer.writeheader()
        writer.writerows(report["table"])
    if not report["complete"]:
        print("NOT COMPLETE: some planned episodes are missing")
    for key, value in report.items():
        if key.startswith("R") and isinstance(value, dict):
            print(key, {k: v for k, v in value.items() if k in ("holds", "average", "trusted", "mean_absolute_error_128",
                                                                "inside", "of", "loss_full_menu", "loss_narrowed_menu")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
