"""The readings of the cap campaign on made-up data with known answers."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import analyze_output_cap_campaign as analysis
from experiments import output_cap_campaign as campaign
from experiments import output_cap_labels as labels

FAMILIES = [f"f{i:02d}" for i in range(36)]
SLUGS = list(campaign.MODELS)


def rows(rate_8, rate_128, lengths_8=(100, 50), lengths_128=(400, 50), cap=16384, repeats=2, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for menu, rate, lengths in ((8, rate_8, lengths_8), (128, rate_128, lengths_128)):
        for family in FAMILIES:
            for workflow in ("low", "high"):
                for repeat in range(1, repeats + 1):
                    out.append({"family": family, "menu": menu, "workflow": workflow, "repeat": repeat,
                                "success": bool(rng.random() < rate), "lengths": list(lengths),
                                "cut": max(lengths) >= cap, "cut_labelled": False, "budget": False,
                                "thinking_tokens": [None], "tokens": 1000, "output": 450, "usd": 0.001})
    return out


def dataset(plan):
    """plan: slug -> {arm: (rate at 8, rate at 128)}"""
    cells = defaultdict(list)
    for i, (slug, arms) in enumerate(plan.items()):
        for j, (arm, rates) in enumerate(arms.items()):
            cells[slug, arm] = rows(*rates, seed=100 * i + j)
    return cells


def steady(rate=0.9):
    return {a: (rate, rate) for a in campaign.CAP_ARMS}


class ReadingsTest(unittest.TestCase):
    def test_two_planted_reversals_without_a_shared_model_are_found(self):
        plan = {SLUGS[0]: {"cap1024": (.95, .2), "cap4096": (.95, .3), "cap16384": (.95, .95)},
                SLUGS[1]: {"cap1024": (.95, .2), "cap4096": (.95, .3), "cap16384": (.95, .95)},
                SLUGS[2]: {"cap1024": (.9, .6), "cap4096": (.9, .6), "cap16384": (.9, .6)},
                SLUGS[3]: {"cap1024": (.9, .6), "cap4096": (.9, .6), "cap16384": (.9, .6)}}
        r = analysis.Readings(dataset(plan), {}, draws=2000)
        found = r.ranking("cap4096", "cap16384", 128)
        self.assertEqual({tuple(p["pair"]) for p in found["reversed"]},
                         {(a, b) for a in SLUGS[:2] for b in SLUGS[2:4]})
        self.assertTrue(found["holds"])
        self.assertFalse(r.ranking("cap4096", "cap16384", 8)["holds"])
        self.assertTrue(r.cap_by_menu()["holds"])

    def test_reversals_that_all_share_one_model_do_not_count(self):
        plan = {SLUGS[0]: {"cap1024": (.95, .1), "cap4096": (.95, .2), "cap16384": (.95, .97)},
                **{s: {a: (.9, .6) for a in campaign.CAP_ARMS} for s in SLUGS[1:4]}}
        found = analysis.Readings(dataset(plan), {}, draws=2000).ranking("cap4096", "cap16384", 128)
        self.assertGreaterEqual(len(found["reversed"]), 2)
        self.assertEqual(found["model_in_every_reversal"], [SLUGS[0]])
        self.assertFalse(found["holds"])

    def test_equal_models_do_not_reverse(self):
        found = analysis.Readings(dataset({s: steady() for s in SLUGS}), {}, draws=2000)
        self.assertEqual(found.ranking("cap4096", "cap16384", 128)["reversed"], [])
        self.assertFalse(found.cap_by_menu()["holds"])

    def test_a_weak_model_is_left_out_of_the_ranking_but_stays_in_the_table(self):
        plan = {SLUGS[0]: steady(), SLUGS[1]: {a: (.3, .3) for a in campaign.CAP_ARMS}}
        r = analysis.Readings(dataset(plan), {}, draws=200)
        self.assertEqual(r.ranking("cap4096", "cap16384", 128)["left_out"], [SLUGS[1]])
        self.assertIn(SLUGS[1], {t["model"] for t in r.table()})

    def test_length_ratio_recovers_a_known_factor(self):
        r = analysis.Readings({(SLUGS[0], "cap16384"): rows(.9, .9, (100, 50), (400, 50))}, {}, draws=500)
        first = r.lengths()["first_response"]
        self.assertAlmostEqual(first["average_ratio"]["estimate"], 4.0)
        self.assertTrue(first["holds"])

    def test_one_run_curve_counts_long_successes_as_failures(self):
        mixed = rows(1, 1, (100,), (900, 100))
        for i, row in enumerate(r for r in mixed if r["menu"] == 128):
            if i % 4 == 0:
                row["lengths"] = [3000, 100]
        cells = {(SLUGS[0], "cap16384"): mixed, (SLUGS[0], "cap1024"): rows(1, .75, seed=5),
                 (SLUGS[0], "cap4096"): rows(1, 1)}
        r = analysis.Readings(cells, {}, draws=200)
        self.assertAlmostEqual(r.predicted(SLUGS[0], 1024, 128).point, 75.0)
        self.assertAlmostEqual(r.predicted(SLUGS[0], 512, 128).point, 0.0)
        self.assertAlmostEqual(r.predicted(SLUGS[0], 3000, 128).point, 100.0)
        self.assertTrue(r.curve()["trusted"])

    def test_curve_is_not_trusted_when_it_misses(self):
        cells = {(SLUGS[0], "cap16384"): rows(1, 1), (SLUGS[0], "cap1024"): rows(1, .5), (SLUGS[0], "cap4096"): rows(1, .6)}
        self.assertFalse(analysis.Readings(cells, {}, draws=200).curve()["trusted"])

    def test_intervals_have_about_the_right_coverage(self):
        boot = analysis.Bootstrap(FAMILIES, draws=400)
        rng = np.random.default_rng(3)
        hits = 0
        for _ in range(300):
            sample = [{"family": f, "x": rng.random() < 0.7} for f in FAMILIES for _ in range(4)]
            low, high = boot.mean(sample, lambda r: r["x"]).interval
            hits += low <= 0.7 <= high
        self.assertGreater(hits / 300, 0.88)

    def test_a_cut_off_hidden_by_the_route_is_still_counted(self):
        base = {"condition": {"family_id": "f", "visible_tools": 128, "workflow": "low"}, "cap": 1024, "errors": [],
                "verdict": {"verified_success": True}}
        def cut(**response):
            return analysis._compact({**base, "responses": [{"output_tokens": 900, "finish_reason": "tool_calls",
                                                             "native_finish_reason": "tool_calls", "usd": 0, **response}]})["cut"]
        self.assertFalse(cut())
        self.assertTrue(cut(native_finish_reason="length"))
        self.assertTrue(cut(output_tokens=1024))
        self.assertTrue(cut(finish_reason="length", native_finish_reason="max_output_tokens"))

    def test_october_link_allows_noise_at_a_perfect_score_and_catches_a_real_change(self):
        slug = "gemini-38-flash"
        october = {(slug, a): rows(1, 1) for a in ("cap1024", "cap16384")}
        near = rows(1, 1)
        near[0]["success"] = False
        r = analysis.Readings({(slug, "cap16384"): near, (slug, "cap1024"): rows(1, .7, seed=1)}, october, draws=500)
        inside = {(c["arm"], c["menu"]): c["inside"] for c in r.link()["checks"]}
        self.assertEqual(inside, {("cap16384", 8): True, ("cap16384", 128): True, ("cap1024", 8): True,
                                  ("cap1024", 128): False})
        self.assertFalse(r.link()["repeated"])

    def test_missing_episodes_are_counted_and_flagged(self):
        r = analysis.Readings(dataset({SLUGS[0]: steady()}), {}, draws=50)
        coverage = r.coverage()
        self.assertEqual(coverage[SLUGS[0]]["missing"]["cap1024"], 0)
        self.assertTrue(coverage[SLUGS[1]]["flagged"])

    def test_the_full_report_can_be_saved(self):
        arms = {arm: (.9, .8) for arm in campaign.ARMS}
        r = analysis.Readings(dataset({s: arms for s in SLUGS}), dataset({s: arms for s in SLUGS[-2:]}), draws=50)
        json.dumps(r.report(), default=lambda v: v.item())


class LabelsTest(unittest.TestCase):
    def test_items_are_spread_evenly_and_a_small_model_passes_its_share_on(self):
        self.assertEqual(labels.spread({"a": 200, "b": 200, "c": 4}, 100), {"a": 48, "b": 48, "c": 4})
        self.assertEqual(sum(labels.spread({"a": 3, "b": 2}, 100).values()), 5)

    def test_kappa_matches_a_hand_calculation(self):
        first = {str(i): v for i, v in enumerate(["listing"] * 5 + ["planning"] * 5)}
        second = {str(i): v for i, v in enumerate(["listing"] * 4 + ["planning"] * 6)}
        result = labels.agreement(first, second)
        self.assertAlmostEqual(result["agreement"], 0.9)
        self.assertAlmostEqual(result["kappa"], 0.8)

    def test_majority_needs_more_than_half_of_the_votes(self):
        sheets = [{"a": "listing", "b": "listing", "c": "listing"}, {"a": "listing", "b": "planning", "c": "planning"},
                  {"a": "listing", "b": "planning", "c": "other"}]
        final = labels.majority(sheets)
        self.assertEqual(final, {"a": "listing", "b": "planning", "c": None})
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "review.csv"
            labels.write_review(path, dict.fromkeys("abc", "text"), sheets, final)
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            self.assertEqual(lines[-1], "a,listing,listing / listing / listing,,text")
            with self.assertRaises(FileExistsError):
                labels.write_review(path, dict.fromkeys("abc", "text"), sheets, final)

    def test_drawing_hides_the_model_and_never_overwrites_sheets(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for part in ("episodes", "trajectories"):
                (folder / part).mkdir()
            slug = "qwen4-35b"
            row = {"job_id": "j", "arm": "cap1024", "cap": 1024, "repeat": 1,
                   "condition": {"visible_tools": 128, "family_id": "f", "workflow": "low"},
                   "responses": [{"index": 0, "finish_reason": "length", "output_tokens": 1024, "thinking_tokens": 12}]}
            summary = {**row, "job_id": "s", "responses": [{**row["responses"][0], "thinking_tokens": 1024}]}
            text = {"job_id": "j", "responses": [{"index": 0, "thinking": "search_files, get_file, ..."}]}
            (folder / "episodes" / f"{slug}.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(summary) + "\n")
            (folder / "trajectories" / f"{slug}.jsonl").write_text(
                json.dumps(text) + "\n" + json.dumps({**text, "job_id": "s"}) + "\n")
            self.assertEqual([i["job_id"] for i in labels.candidates(folder)[slug]], ["j"])
            labels.draw(folder, folder / "labels")
            sheet = (folder / "labels" / "sheet-A.csv").read_text()
            self.assertIn("search_files", sheet)
            self.assertNotIn(slug, sheet)
            with self.assertRaises(SystemExit):
                labels.draw(folder, folder / "labels")


if __name__ == "__main__":
    unittest.main()
