"""Offline tests of the cap campaign: real transport against a local server, no hosted request."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from bottleneckbench.design import Split, tasks_for_split
from bottleneckbench.runtime import _reference_answer
from experiments import output_cap_campaign as campaign

# The short and long versions of a task share their text, so these tests use the long version only.
TASKS = {task.request: task for task in tasks_for_split(Split.MAIN) if task.workflow.value == "high"}
QWEN = campaign.MODELS["qwen4-35b"]


class FakeRouter:
    """Solves every task by its reference program; ``script`` can override a reply."""

    def __init__(self, script=None, output_tokens=50):
        self.script, self.output_tokens = script, output_tokens
        self.requests: list[dict] = []
        self.lock = threading.Lock()

    def reply(self, request: dict) -> tuple[int, dict]:
        with self.lock:
            self.requests.append(request)
            number = len(self.requests)
        if self.script:
            scripted = self.script(number, request)
            if scripted is not None:
                return scripted
        task = TASKS[request["messages"][1]["content"]]
        step = sum(m["role"] == "assistant" for m in request["messages"])
        message: dict = {"role": "assistant", "content": ""}
        if request.get("reasoning") != {"enabled": False}:
            message["reasoning"] = "Which tool fits?"
        finish = "stop"
        if step < len(task.program):
            chosen = task.program[step]
            message["tool_calls"] = [{"id": f"c{step}", "type": "function", "function": {
                "name": chosen.tool_name, "arguments": json.dumps(chosen.argument_map)}}]
            finish = "tool_calls"
        else:
            message["content"] = _reference_answer(task)
        return 200, self.body(request, message, finish, self.output_tokens)

    @staticmethod
    def body(request, message, finish, output_tokens, cost=0.001):
        return {"id": "gen", "model": request["model"], "provider": "Fake",
                "choices": [{"message": message, "finish_reason": finish, "native_finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": output_tokens, "cost": cost,
                          "completion_tokens_details": {"reasoning_tokens": 7}}}


@contextmanager
def serve(router: FakeRouter):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code, body = router.reply(request)
            data = json.dumps(body).encode()
            if code == -2:  # hang up without a word
                self.close_connection = True
                return
            if code == -1:  # promise a body, then hang up
                self.send_response(200)
                self.send_header("Content-Length", "500")
                self.end_headers()
                self.wfile.write(b'{"id"')
                self.close_connection = True
                return
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


def run(folder: Path, router: FakeRouter, jobs, *, model=QWEN, ceiling=5.0, workers=4, retries=0, plan="p"):
    budget = campaign.Budget(ceiling, folder / "spend.jsonl")
    with serve(router) as url:
        runner = campaign.Runner(folder, plan, budget, "unused", client_factory=lambda m: campaign.RecordingClient(
            m, "test-key", budget, endpoint=url, max_retries=retries, minimum_request_interval_seconds=0.0), pauses=())
        runner.run_model(model, jobs, workers)
    return runner, budget, campaign.read_jsonl(folder / "episodes" / f"{model.slug}.jsonl")


class PlanTest(unittest.TestCase):
    def test_planned_episode_counts_match_the_protocol(self):
        totals = Counter()
        for model in campaign.MODELS.values():
            for job in campaign.jobs_for(model):
                totals[job.arm] += 1
        self.assertEqual(sum(totals[a] for a in campaign.CAP_ARMS), 8640)
        self.assertEqual(totals["cap1024"], totals["cap4096"])
        self.assertEqual(totals["cap4096"], totals["cap16384"])
        self.assertEqual(totals["off1024"], 1152)
        self.assertEqual(totals["full16384"], 576)

    def test_caps_of_a_condition_are_adjacent_and_not_in_a_fixed_order(self):
        jobs = campaign.jobs_for(campaign.MODELS["minimax-m31-flash"])
        orders = Counter()
        for start in range(0, len(jobs), 3):
            block = jobs[start:start + 3]
            self.assertEqual(len({(j.condition.condition_id, j.repeat) for j in block}), 1)
            self.assertEqual({j.arm for j in block}, set(campaign.CAP_ARMS))
            orders[tuple(j.arm for j in block)] += 1
        self.assertEqual(len(orders), 6)

    def test_october_models_keep_octobers_condition_ids(self):
        path = campaign.ROOT / "results/prospective-execution/completion-cap-sweep-1/repeat-1/gemini-38-flash-cap1024.jsonl"
        if not path.exists():
            self.skipTest("October rows are not present")
        october = {json.loads(line)["condition_id"] for line in path.read_text().splitlines()}
        ours = {c.condition_id for c in campaign.conditions_for(campaign.MODELS["gemini-38-flash"])}
        self.assertEqual(len(ours & october), 144)

    def test_a_changed_plan_or_runner_is_refused(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(campaign, "PLAN_PATH", campaign.ROOT / "build" / Path(folder).name / "plan.json"), \
                mock.patch.object(campaign, "OUT_DIR", Path(folder)):
            campaign.freeze()
            campaign.load_checked_plan()
            with self.assertRaisesRegex(SystemExit, "already frozen"):
                campaign.freeze()
            with mock.patch.object(campaign, "CEILING_USD", 1000.0), self.assertRaisesRegex(SystemExit, "ceiling_usd"):
                campaign.load_checked_plan()
            edited = json.loads(campaign.PLAN_PATH.read_text())
            edited["ceiling_usd"] = 1000.0
            campaign.PLAN_PATH.write_text(json.dumps(edited))
            with self.assertRaisesRegex(SystemExit, "edited"):
                campaign.load_checked_plan()
            campaign.PLAN_PATH.unlink()
            campaign.PLAN_PATH.parent.rmdir()


class EpisodeTest(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.folder = Path(self._directory.name)

    def pick(self, arm, menu, count=1, model=QWEN, repeat=1):
        return [j for j in campaign.jobs_for(model)
                if j.arm == arm and j.condition.visible_tools == menu and j.repeat == repeat
                and j.condition.workflow.value == "high"][:count]

    def test_reference_solver_succeeds_and_every_response_is_recorded(self):
        router = FakeRouter()
        jobs = self.pick("cap4096", 128, 6)
        runner, budget, rows = run(self.folder, router, jobs)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["verdict"]["verified_success"] for r in rows))
        for row in rows:
            self.assertEqual(len(row["responses"]), row["efficiency"]["model_responses_received"])
            self.assertEqual(sum(r["output_tokens"] for r in row["responses"]), row["usage"]["completion_tokens"])
            self.assertEqual(row["responses"][0]["menu"], 128)
            self.assertLess(row["responses"][1]["menu"], 128)
            self.assertEqual(row["responses"][0]["thinking_tokens"], 7)
        self.assertAlmostEqual(budget.spent, 0.001 * len(router.requests))
        sent = router.requests[0]
        self.assertEqual(sent["max_tokens"], 4096)
        self.assertEqual(sent["provider"], {"only": ["io-net/fp8"], "allow_fallbacks": False,
                                            "data_collection": "deny", "require_parameters": True})
        self.assertNotIn("reasoning", sent)
        texts = campaign.read_jsonl(self.folder / "trajectories" / "qwen4-35b.jsonl")
        self.assertEqual(texts[0]["responses"][0]["thinking"], "Which tool fits?")
        everything = "".join(p.read_text() for p in self.folder.rglob("*.jsonl"))
        self.assertNotIn("test-key", everything)

    def test_thinking_off_and_full_menu_arms_change_only_their_setting(self):
        router = FakeRouter()
        run(self.folder, router, self.pick("off1024", 128))
        self.assertTrue(all(r["reasoning"] == {"enabled": False} and r["max_tokens"] == 1024 for r in router.requests))
        router = FakeRouter()
        _, _, rows = run(self.folder / "full", router, self.pick("full16384", 128))
        self.assertTrue(all(len(r["tools"]) == 128 and "reasoning" not in r for r in router.requests))
        self.assertEqual({r["menu"] for r in rows[0]["responses"]}, {128})

    def test_repeats_use_different_seeds_and_arms_share_them(self):
        seeds = {}
        condition = self.pick("cap1024", 8)[0].condition
        for arm in ("cap1024", "cap16384"):
            for repeat in (1, 2):
                router = FakeRouter()
                job = next(j for j in campaign.jobs_for(QWEN) if j.arm == arm and j.repeat == repeat
                           and j.condition == condition)
                run(self.folder / f"{arm}{repeat}", router, [job])
                seeds[arm, repeat] = router.requests[0]["seed"]
        self.assertEqual(seeds["cap1024", 1], seeds["cap16384", 1])
        self.assertEqual(seeds["cap1024", 2], seeds["cap16384", 2])
        self.assertNotEqual(seeds["cap1024", 1], seeds["cap1024", 2])

    def test_a_cut_off_response_is_a_failure_and_keeps_its_length(self):
        def cut(number, request):
            return 200, FakeRouter.body(request, {"content": None, "reasoning": "listing"}, "length", 1024)
        _, _, rows = run(self.folder, FakeRouter(cut), self.pick("cap1024", 128))
        self.assertFalse(rows[0]["verdict"]["verified_success"])
        self.assertIn("model_finish_length", rows[0]["errors"])
        self.assertEqual([r["output_tokens"] for r in rows[0]["responses"]], [1024])

    def test_a_service_failure_is_retried_as_a_new_episode_and_logged(self):
        def flaky(number, request):
            return (500, {"error": {"message": "down", "code": 500}}) if number == 1 else None
        runner, _, rows = run(self.folder, FakeRouter(flaky), self.pick("cap1024", 8), workers=1)
        self.assertEqual(len(rows), 1)
        failures = campaign.read_jsonl(self.folder / "service-failures" / "qwen4-35b.jsonl")
        self.assertEqual([f["attempt"] for f in failures], [1])

    def test_three_service_failures_leave_the_episode_missing_even_after_a_restart(self):
        def down(number, request):
            return 500, {"error": {"message": "down", "code": 500}}
        jobs = self.pick("cap1024", 8)
        router = FakeRouter(down)
        run(self.folder, router, jobs)
        self.assertEqual(len(router.requests), 3)
        router = FakeRouter()
        _, _, rows = run(self.folder, router, jobs)
        self.assertEqual((len(router.requests), rows), (0, []))

    def test_no_credits_stops_everything_at_once(self):
        def broke(number, request):
            return 402, {"error": {"message": "Insufficient credits", "code": 402}}
        router = FakeRouter(broke)
        runner, _, rows = run(self.folder, router, self.pick("cap1024", 8, 30), workers=2)
        self.assertTrue(runner.stop.is_set())
        self.assertLessEqual(len(router.requests), 4)

    def test_the_ceiling_stops_new_episodes_before_it_is_passed(self):
        def costly(number, request):
            code, body = FakeRouter().reply(request)
            body["usage"]["cost"] = 0.02
            return code, body
        runner, budget, rows = run(self.folder, FakeRouter(costly), self.pick("cap1024", 8, 40), ceiling=0.5)
        self.assertGreater(len(rows), 0)
        self.assertLess(len(rows), 36)
        self.assertLessEqual(budget.spent, 0.5 + 4 * 0.02)  # the fake server bills more than any real price

    def test_restart_skips_finished_episodes_and_refuses_another_plan(self):
        jobs = self.pick("cap1024", 8, 5)
        run(self.folder, FakeRouter(), jobs[:2])
        path = self.folder / "episodes" / "qwen4-35b.jsonl"
        with path.open("a") as handle:
            handle.write('{"job_id": "half')  # a crash in the middle of a row
        router = FakeRouter()
        _, budget, rows = run(self.folder, router, jobs)
        self.assertEqual(Counter(r["job_id"] for r in rows), Counter(j.job_id for j in jobs))
        with self.assertRaises(campaign.Halt):
            run(self.folder, FakeRouter(), jobs, plan="another")

    def test_a_paid_reply_from_the_wrong_model_is_still_metered(self):
        def wrong(number, request):
            return 200, FakeRouter.body({"model": "someone/else"}, {"content": "hi"}, "stop", 5, cost=0.01)
        _, budget, rows = run(self.folder, FakeRouter(wrong), self.pick("cap1024", 8), workers=1)
        self.assertEqual(rows, [])
        self.assertAlmostEqual(budget.spent, 0.03)

    def test_a_dropped_connection_is_retried_charged_and_does_not_stop_the_model(self):
        def cut(number, request):
            return (-1, {}) if number == 1 else None
        runner, budget, rows = run(self.folder, FakeRouter(cut), self.pick("cap1024", 8, 5), workers=1, retries=1)
        self.assertEqual((len(rows), runner.reasons), (5, {}))
        dropped = [d for r in rows for d in r["discarded_responses"]]
        self.assertEqual([d["transport_error"] for d in dropped], ["ConnectionResetError"])
        self.assertGreater(dropped[0]["usd"], 1024 * QWEN.price_out / 1e6)

    def test_a_connection_closed_without_any_reply_is_retried_and_charged(self):
        def silent(number, request):
            return (-2, {}) if number == 1 else None
        runner, budget, rows = run(self.folder, FakeRouter(silent), self.pick("cap1024", 8), workers=1, retries=1)
        self.assertEqual((len(rows), runner.reasons), (1, {}))
        self.assertGreater(rows[0]["discarded_responses"][0]["usd"], 1024 * QWEN.price_out / 1e6)

    def test_a_refused_connection_costs_nothing(self):
        budget = campaign.Budget(5.0, self.folder / "spend.jsonl")
        client = campaign.RecordingClient(QWEN, "k", budget, endpoint="http://127.0.0.1:9/v1", max_retries=0)
        campaign.Runner(self.folder, "p", budget, "x", client_factory=lambda m: client, pauses=()).run_model(
            QWEN, self.pick("cap1024", 8), 1)
        self.assertEqual(budget.spent, 0)

    def test_the_last_model_waits_for_the_others(self):
        rows = self.folder / "episodes"
        rows.mkdir()
        others = [s for s in campaign.MODELS if s != campaign.LAST]
        with mock.patch.object(campaign, "OUT_DIR", self.folder), mock.patch.object(
                campaign, "jobs_for", lambda m: [mock.Mock(job_id=f"{m.slug}-1")]), \
                mock.patch.object(campaign, "load_checked_plan", lambda: "p"), \
                mock.patch.object(campaign, "execute", return_value=0) as execute:
            with mock.patch.object(campaign.sys, "argv", ["x", "run"]):
                campaign.main()
            self.assertEqual(list(execute.call_args.args[0]), others)
            last = ["x", "run", "--slugs", campaign.LAST]
            with mock.patch.object(campaign.sys, "argv", last), self.assertRaisesRegex(SystemExit, "starts last"):
                campaign.main()
            for slug in others[1:]:
                (rows / f"{slug}.jsonl").write_text(json.dumps({"job_id": f"{slug}-1", "plan_hash": "p"}) + "\n")
            with mock.patch.object(campaign.sys, "argv", last), self.assertRaisesRegex(SystemExit, others[0]):
                campaign.main()
            with mock.patch.object(campaign.sys, "argv", last + ["--given-up", others[0]]):
                campaign.main()
            self.assertEqual(list(execute.call_args.args[0]), [campaign.LAST])

    def test_a_body_that_never_ends_hits_the_deadline(self):
        class Endless:
            headers, status, length = {}, 200, 0
            def read1(self, _):
                return b" "
        with self.assertRaises(TimeoutError):
            campaign._Body(Endless(), campaign.time.monotonic() + 0.05).read()

    def test_unexpected_client_errors_never_carry_the_key(self):
        budget = campaign.Budget(5.0, self.folder / "spend.jsonl")
        client = campaign.RecordingClient(QWEN, "sk-secret\n", budget, endpoint="http://127.0.0.1:9/v1", max_retries=0)
        runner = campaign.Runner(self.folder, "p", budget, "x", client_factory=lambda m: client, pauses=())
        runner.run_model(QWEN, self.pick("cap1024", 8), 1)
        written = "".join(p.read_text() for p in self.folder.rglob("*.jsonl")) + str(runner.reasons)
        self.assertIn("client failure: ValueError", written)
        self.assertNotIn("sk-secret", written)

    def test_a_malformed_key_is_refused_without_being_shown(self):
        with mock.patch.dict(campaign.os.environ, {campaign.API_KEY_ENV: "sk-se\ncret"}):
            with self.assertRaises(SystemExit) as caught:
                campaign.api_key()
        self.assertNotIn("sk-se", str(caught.exception))

    def test_the_ceiling_binds_inside_an_episode(self):
        budget = campaign.Budget(0.02, self.folder / "spend.jsonl")
        budget.hold(0.015)
        with self.assertRaises(campaign.Halt):
            budget.hold(0.01)
        self.assertEqual(budget.closed, "spending ceiling")

    def test_a_model_waits_for_running_episodes_instead_of_giving_up(self):
        room = 3.5 * campaign.reservation(QWEN, campaign.ARMS["cap1024"])
        def cheap(number, request):
            code, body = FakeRouter().reply(request)
            body["usage"]["cost"] = 1e-6
            return code, body
        with mock.patch.object(campaign.threading.Event, "wait", lambda self, t=None: campaign.time.sleep(0.01)):
            runner, _, rows = run(self.folder, FakeRouter(cheap), self.pick("cap1024", 8, 12), ceiling=room)
        self.assertEqual((len(rows), runner.reasons), (12, {}))

    def test_running_out_of_credit_does_not_use_up_attempts(self):
        def broke(number, request):
            return 402, {"error": {"message": "Insufficient credits", "code": 402}}
        jobs = self.pick("cap1024", 8, 4)
        for _ in range(4):
            run(self.folder, FakeRouter(broke), jobs)
        _, _, rows = run(self.folder, FakeRouter(), jobs)  # after a top-up
        self.assertEqual(len(rows), 4)

    def test_an_unwritable_spend_log_stops_paying(self):
        router = FakeRouter()
        original = campaign.Budget.spend
        def broken(budget, slug, usd):
            budget.log = self.folder  # a directory cannot be opened for writing
            original(budget, slug, usd)
        with mock.patch.object(campaign.Budget, "spend", broken):
            runner, budget, rows = run(self.folder, router, self.pick("cap1024", 8, 10), workers=1, retries=3)
        self.assertEqual((len(router.requests), rows), (1, []))
        self.assertIn("spend log", budget.closed)

    def test_a_spend_line_cut_short_by_a_crash_does_not_swallow_the_next(self):
        log = self.folder / "spend.jsonl"
        log.write_text('{"slug": "a", "usd": 1.5}\n{"slug": "a", "us')
        budget = campaign.Budget(80, log)
        budget.spend("a", 2.0)
        self.assertAlmostEqual(campaign.Budget(80, log).spent, 3.5)

    def test_odd_characters_in_model_output_are_stored(self):
        def odd(number, request):
            return 200, FakeRouter.body(request, {"content": "\ud800 broken", "reasoning": "\ud800"}, "stop", 5)
        _, _, rows = run(self.folder, FakeRouter(odd), self.pick("cap1024", 8))
        self.assertEqual(len(rows), 1)

    def test_a_crash_of_the_main_loop_stops_the_workers_before_the_lock_is_released(self):
        router = FakeRouter()
        alive_when_unlocked = []
        real_unlink = Path.unlink
        def unlink(path, **kwargs):
            if path.name == ".campaign.lock":
                alive_when_unlocked.append(sum(t.name == QWEN.slug for t in threading.enumerate()))
            return real_unlink(path, **kwargs)
        with serve(router) as url, mock.patch.object(campaign, "OUT_DIR", self.folder), \
                mock.patch.object(campaign, "ENDPOINT", url), mock.patch.object(campaign, "_line", side_effect=KeyError), \
                mock.patch.object(campaign, "api_key", lambda: "test-key"), mock.patch.object(Path, "unlink", unlink), \
                mock.patch.object(campaign.signal, "signal"):
            with self.assertRaises(KeyError):
                campaign.execute({QWEN.slug: self.pick("cap1024", 8, 36)}, {QWEN.slug: (self.folder, "p")}, 2)
            stopped_at = len(router.requests)
            campaign.time.sleep(0.5)
            self.assertEqual(len(router.requests), stopped_at)
        self.assertEqual(alive_when_unlocked, [0])

    def test_a_replaced_route_gets_its_own_smoke_test(self):
        before = campaign.smoke_place(QWEN.slug)
        other = campaign.Model(**{**QWEN.__dict__, "route": "alibaba"})
        with mock.patch.dict(campaign.MODELS, {QWEN.slug: other}):
            self.assertNotEqual(campaign.smoke_place(QWEN.slug), before)


class BodyTest(unittest.TestCase):
    def test_cost_falls_back_to_listed_prices(self):
        body = json.dumps({"usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}})
        record = campaign.read_body(body, 0.1, 0.4)["record"]
        self.assertAlmostEqual(record["usd"], 0.5)
        self.assertFalse(record["usd_reported"])

    def test_unreadable_bodies_do_not_raise(self):
        for body in ("", "not json", "[]", '{"choices": [null]}', '{"usage": null, "choices": []}'):
            self.assertEqual(campaign.read_body(body, 1, 1)["record"]["usd"], 0)

    def test_thinking_is_read_from_every_known_field(self):
        for message in ({"reasoning": "x"}, {"reasoning_content": "x"}, {"reasoning_details": [{"text": "x"}]},
                        {"reasoning_details": [{"summary": "x"}]}):
            body = json.dumps({"choices": [{"message": message}]})
            self.assertEqual(campaign.read_body(body, 1, 1)["thinking"], "x")


if __name__ == "__main__":
    unittest.main()
