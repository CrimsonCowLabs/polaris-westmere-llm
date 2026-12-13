import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

from config_ab import main as config_ab_main
from config_ab import (MemSampler, apply_overrides, config_env_text, env_by_config, env_value,
                       failed_result, is_spill, journal_cmd, parse_config, parse_fdinfo,
                       render_table, save_journal,
                       replay_session, restoring, spill_reasons, spilled_mib, summarize,
                       parse_config_env, replay_target, through_prewarm_proxy, Turns,
                       with_env_line,
                       with_env_value)
from test_replay import ANSWER, answering_server, fake_llama_server, record, two_turns

ENV = """# /etc/default/llama-server: host-local
LLAMA_HOST=10.0.0.5            # this host's address
LLAMA_PORT=8080
LLAMA_ARGS=-a gpt-oss-20b -c 65536 --n-cpu-moe 14 --metrics
"""


class EnvFile(unittest.TestCase):
    def test_reads_value_without_trailing_comment(self):
        self.assertEqual(env_value(ENV, "LLAMA_HOST"), "10.0.0.5")
        self.assertEqual(env_value(ENV, "LLAMA_ARGS"),
                         "-a gpt-oss-20b -c 65536 --n-cpu-moe 14 --metrics")

    def test_hash_inside_a_value_is_not_a_comment(self):
        env = "LLAMA_ARGS=-ot blk\\.#1=CPU --metrics   # note\n"
        self.assertEqual(env_value(env, "LLAMA_ARGS"), "-ot blk\\.#1=CPU --metrics")

    def test_rewrites_only_the_named_line(self):
        out = with_env_value(ENV, "LLAMA_ARGS", "-a x --swa-full")
        self.assertEqual(out, ENV.replace(
            "-a gpt-oss-20b -c 65536 --n-cpu-moe 14 --metrics", "-a x --swa-full"))


    def test_env_line_replaces_an_existing_key(self):
        out = with_env_line(ENV, "LLAMA_PORT", "9090")
        self.assertEqual(out, ENV.replace("LLAMA_PORT=8080", "LLAMA_PORT=9090"))

    def test_env_line_is_appended_when_the_key_is_new(self):
        self.assertEqual(with_env_line(ENV, "GGML_OP_OFFLOAD_MIN_BATCH", "4"),
                         ENV + "GGML_OP_OFFLOAD_MIN_BATCH=4\n")

    def test_env_line_refuses_a_key_set_twice(self):
        # systemd applies the last assignment; replacing the first would be a no-op.
        with self.assertRaises(ValueError):
            with_env_line("K=32\nA=1\nK=4\n", "K", "1")

    def test_env_line_appended_after_a_last_line_without_newline(self):
        self.assertEqual(with_env_line("A=1", "B", "2"), "A=1\nB=2\n")

    def test_config_env_text_sets_args_then_each_extra_line(self):
        out = config_env_text(ENV, "-t 6", [("LLAMA_PORT", "9090"),
                                            ("GGML_OP_OFFLOAD_MIN_BATCH", "4")])
        self.assertEqual(out, ENV.replace("LLAMA_PORT=8080", "LLAMA_PORT=9090")
                         .replace("-a gpt-oss-20b -c 65536 --n-cpu-moe 14 --metrics", "-t 6")
                         + "GGML_OP_OFFLOAD_MIN_BATCH=4\n")

    def test_config_env_text_without_extras_only_changes_args(self):
        self.assertEqual(config_env_text(ENV, "-t 6", []),
                         with_env_value(ENV, "LLAMA_ARGS", "-t 6"))


BASE = "-a gpt-oss-20b -c 65536 -ngl 99 --n-cpu-moe 14 -t 12 --metrics"


class Configs(unittest.TestCase):
    def test_override_replaces_existing_flag_value_in_place(self):
        self.assertEqual(apply_overrides(BASE, "--n-cpu-moe 18"),
                         "-a gpt-oss-20b -c 65536 -ngl 99 --n-cpu-moe 18 -t 12 --metrics")

    def test_new_flags_are_appended_with_or_without_values(self):
        self.assertEqual(apply_overrides(BASE, "--swa-full -ctk q8_0"),
                         BASE + " --swa-full -ctk q8_0")

    def test_empty_override_is_the_base_config(self):
        self.assertEqual(apply_overrides(BASE, ""), BASE)

    def test_config_spec_is_name_equals_overrides(self):
        self.assertEqual(parse_config("swa-full=--n-cpu-moe 18 --swa-full"),
                         ("swa-full", "--n-cpu-moe 18 --swa-full"))
        self.assertEqual(parse_config("baseline="), ("baseline", ""))

    def test_config_spec_needs_a_file_safe_name(self):
        for bad in ("--n-cpu-moe 12", "=--swa-full", "a b=--x"):
            with self.assertRaises(ValueError):
                parse_config(bad)

    def test_config_env_spec_is_name_equals_key_equals_value(self):
        self.assertEqual(parse_config_env("t12-min4=GGML_OP_OFFLOAD_MIN_BATCH=4"),
                         ("t12-min4", "GGML_OP_OFFLOAD_MIN_BATCH", "4"))
        self.assertEqual(parse_config_env("a=X=b=c"), ("a", "X", "b=c"))
        self.assertEqual(parse_config_env("a=EMPTY="), ("a", "EMPTY", ""))

    def test_config_env_spec_rejects_bad_names_keys_and_llama_args(self):
        for bad in ("noequals", "a=novalue", "=K=1", "a b=K=1", "a=1K=1", "a=K-X=1",
                    "a=LLAMA_ARGS=-t 6", "a=K=1\nLLAMA_ARGS=x", "a=K=4\r", "a=K=4 ",
                    "a=K='{\"x\":1}'", 'a=K="4"', "a=K=a\\b"):
            with self.assertRaises(ValueError, msg=bad):
                parse_config_env(bad)

    def test_env_lines_are_grouped_per_config_in_order(self):
        self.assertEqual(env_by_config(["a", "b", "c"], [("b", "K", "1"), ("a", "J", "2"),
                                                         ("b", "L", "3")]),
                         {"a": [("J", "2")], "b": [("K", "1"), ("L", "3")], "c": []})

    def test_env_line_for_an_unknown_config_is_an_error(self):
        with self.assertRaises(ValueError):
            env_by_config(["a"], [("typo", "K", "1")])


def row(ttft_s=None, cache_n=None, prompt_n=None, tg_tps=None, **extra):
    return {"ttft_s": ttft_s, "cache_n": cache_n, "prompt_n": prompt_n,
            "pp_tps": None, "tg_n": None, "tg_tps": tg_tps, **extra}


class Summary(unittest.TestCase):
    def test_ttft_median_p90_max_total(self):
        s = summarize([row(t) for t in (7, 1, 10, 3, 5, 2, 9, 4, 8, 6)])
        self.assertEqual((s["ttft_median"], s["ttft_p90"], s["ttft_max"], s["ttft_total"]),
                         (5.5, 9, 10, 55))
        self.assertEqual(s["requests"], 10)

    def test_requests_without_a_token_are_left_out_of_ttft(self):
        s = summarize([row(2.0), row(None), row(4.0)])
        self.assertEqual((s["ttft_median"], s["ttft_total"], s["requests"]), (3.0, 6.0, 3))

    def test_cached_share_is_cached_over_all_prompt_tokens(self):
        s = summarize([row(1, cache_n=0, prompt_n=1000),
                       row(1, cache_n=1000, prompt_n=200),
                       row(1, cache_n=1200, prompt_n=600)])
        self.assertAlmostEqual(s["cached_share"], 2200 / 4000)

    def test_decode_median(self):
        s = summarize([row(1, tg_tps=4.0), row(1, tg_tps=5.0), row(1, tg_tps=None),
                       row(1, tg_tps=4.5)])
        self.assertEqual(s["decode_median"], 4.5)

    def test_abort_capped_requests_are_counted_and_left_out_of_decode(self):
        s = summarize([row(1, tg_tps=4.0, abort_capped=False),
                       row(2, tg_tps=50.0, abort_capped=True),
                       row(3, tg_tps=5.0, abort_capped=False)])
        self.assertEqual((s["decode_median"], s["abort_capped"]), (4.5, 1))
        self.assertEqual((s["ttft_median"], s["requests"]), (2, 3))

    def test_rows_without_the_mark_count_as_not_abort_capped(self):
        self.assertEqual(summarize([row(1, tg_tps=4.0)])["abort_capped"], 0)

    def test_empty_replay_has_no_numbers(self):
        s = summarize([row(None)])
        self.assertIsNone(s["ttft_median"])
        self.assertIsNone(s["cached_share"])
        self.assertIsNone(s["decode_median"])


class FakeService:
    """In-memory stand-in for the systemd unit + its EnvironmentFile."""

    def __init__(self, env, backup=None):
        self.env, self.backup, self.restarts = env, backup, 0

    def read_env(self):
        return self.env

    def write_env(self, text):
        self.env = text

    def read_backup(self):
        return self.backup

    def save_backup(self, text):
        self.backup = text

    def remove_backup(self):
        self.backup = None

    def restart(self):
        self.restarts += 1

    def wait_healthy(self):
        pass

    def journal(self, since):
        return f"log since {since}\n"


class Restore(unittest.TestCase):
    def run_guarded(self, svc, exc=None):
        with restoring(svc):
            svc.write_env(with_env_value(ENV, "LLAMA_ARGS", "--n-cpu-moe 12"))
            svc.restart()
            if exc:
                raise exc

    def assert_restored(self, svc):
        self.assertEqual(svc.env, ENV)
        self.assertEqual(svc.restarts, 2)
        self.assertIsNone(svc.backup)

    def test_restores_after_success(self):
        svc = FakeService(ENV)
        self.run_guarded(svc)
        self.assert_restored(svc)

    def test_restores_after_failure_and_reraises(self):
        svc = FakeService(ENV)
        with self.assertRaises(RuntimeError):
            self.run_guarded(svc, RuntimeError("server never became healthy"))
        self.assert_restored(svc)

    def test_restores_after_ctrl_c(self):
        svc = FakeService(ENV)
        with self.assertRaises(KeyboardInterrupt):
            self.run_guarded(svc, KeyboardInterrupt())
        self.assert_restored(svc)

    def test_slow_restored_server_does_not_mask_the_outcome(self):
        svc = FakeService(ENV)

        def never_healthy():
            raise RuntimeError("not healthy after 300 s")
        svc.wait_healthy = never_healthy
        self.run_guarded(svc)  # no exception
        self.assert_restored(svc)

    def test_keeps_backup_while_running(self):
        svc = FakeService(ENV)
        with restoring(svc):
            self.assertEqual(svc.backup, ENV)

    def test_refuses_to_start_over_a_backup_from_an_unrestored_run(self):
        modified = with_env_value(ENV, "LLAMA_ARGS", "--n-cpu-moe 12")
        svc = FakeService(modified, backup=ENV)
        with self.assertRaises(RuntimeError):
            with restoring(svc):
                self.fail("must not run")
        self.assertEqual((svc.env, svc.backup, svc.restarts), (modified, ENV, 0))


def result(name, args, spill=False, decode=None, gtt_growth=0.0, **summary):
    s = {"requests": 20, "ttft_median": 10.6, "ttft_p90": 30.04, "ttft_max": 67.0,
         "ttft_total": 252.4, "cached_share": 0.9123, "decode_median": 4.9}
    s.update(summary)
    return {"name": name, "args": args, "summary": s, "decode": decode,
            "mem": {"vram_peak_mib": 7656.4, "gtt_peak_mib": 950.2,
                    "gtt_growth_mib": gtt_growth,
                    "spilled_mib": 692.0 if spill else 0.0, "spill": spill}}


class Table(unittest.TestCase):
    def test_one_row_per_config_with_every_column(self):
        md = render_table([result("swa-checkpoints", "--n-cpu-moe 14", decode=4.88),
                           result("swa-full", "--n-cpu-moe 18 --swa-full",
                                  ttft_median=None, ttft_p90=None, ttft_max=None,
                                  ttft_total=None, cached_share=None)])
        lines = md.splitlines()
        self.assertEqual(lines[0], "| Config | TTFT median | p90 | max | total | cached "
                                   "| peak VRAM | peak GTT | GTT growth | decode |")
        self.assertEqual(lines[1], "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        self.assertEqual(lines[2], "| swa-checkpoints | 10.6 s | 30.0 s | 67.0 s | 252 s "
                                   "| 91.2% | 7656 MiB | 950 MiB | +0 MiB | 4.88 tok/s |")
        self.assertEqual(lines[3], "| swa-full | – | – | – | – | – | 7656 MiB | 950 MiB "
                                   "| +0 MiB | – |")
        self.assertIn("- `swa-full`: `--n-cpu-moe 18 --swa-full`", lines)

    def test_spill_is_flagged_in_the_row_and_called_out_loudly(self):
        md = render_table([result("n12", "--n-cpu-moe 12", spill=True)])
        row_line = md.splitlines()[2]
        self.assertIn("950 MiB **SPILL**", row_line)
        self.assertIn("**WARNING: `n12` spilled VRAM into GTT", md)
        self.assertIn("6–7×", md)

    def test_failed_config_gets_a_row_and_its_error(self):
        md = render_table([result("a", ""), failed_result("n10", "--n-cpu-moe 10",
                                                          "llama-server not healthy")])
        self.assertIn("| n10 | failed | – | – | – | – | – | – | – | – |", md)
        self.assertIn("> `n10` failed: llama-server not healthy", md)

    def test_extra_env_lines_are_listed_with_the_args(self):
        r = result("min4", "-t 12")
        r["env"] = [("GGML_OP_OFFLOAD_MIN_BATCH", "4"), ("X", "y z")]
        md = render_table([r, result("plain", "-t 6")])
        self.assertIn("- `min4`: `-t 12` with env `GGML_OP_OFFLOAD_MIN_BATCH=4`, `X=y z`",
                      md.splitlines())
        self.assertIn("- `plain`: `-t 6`", md.splitlines())

    def test_gtt_growth_spill_is_called_out_with_the_growth(self):
        r = result("n12", "--n-cpu-moe 12", gtt_growth=700.4)
        r["mem"].update(spilled_mib=None, spill=True)
        md = render_table([r])
        self.assertIn("| 950 MiB **SPILL** | +700 MiB |", md.splitlines()[2])
        self.assertIn("GTT grew 700 MiB during the replay (no fdinfo", md)

    def test_results_from_before_growth_tracking_still_render(self):
        r = result("old", "", decode=4.9)
        del r["mem"]["gtt_growth_mib"]
        self.assertIn("| 950 MiB | – | 4.90 tok/s |", render_table([r]).splitlines()[2])

    def test_abort_capped_requests_are_noted_with_the_args(self):
        md = render_table([result("a", "-t 6", abort_capped=1),
                           result("b", "-t 6", abort_capped=2), result("c", "-t 6")])
        lines = md.splitlines()
        self.assertIn("- `a`: `-t 6` (1 client-aborted request capped at what the "
                      "client received)", lines)
        self.assertIn("- `b`: `-t 6` (2 client-aborted requests capped at what the "
                      "client received)", lines)
        self.assertIn("- `c`: `-t 6`", lines)

    def test_no_warning_without_spill(self):
        self.assertNotIn("WARNING", render_table([result("a", "")]))


FDINFO_N12 = """pos:\t0
drm-driver:\tamdgpu
drm-client-id:\t202
drm-total-gtt:\t1813716 KiB
drm-memory-vram:\t7908852 KiB
drm-memory-gtt: \t1813716 KiB
drm-memory-cpu: \t0 KiB
amd-evicted-vram:\t0 KiB
amd-requested-vram:\t8617488 KiB
amd-requested-gtt:\t1105080 KiB
drm-engine-gfx:\t1644710665 ns
"""


def fdinfo(client, vram, gtt, req_vram, req_gtt):
    return (f"drm-driver:\tamdgpu\ndrm-client-id:\t{client}\n"
            f"drm-memory-vram:\t{vram} KiB\ndrm-memory-gtt: \t{gtt} KiB\n"
            f"amd-requested-vram:\t{req_vram} KiB\namd-requested-gtt:\t{req_gtt} KiB\n")


class Spill(unittest.TestCase):
    # /proc/<llama-server>/fdinfo on the RX 570, 64k context, mid-prefill.
    def test_reads_amdgpu_fdinfo(self):
        self.assertEqual(parse_fdinfo(FDINFO_N12),
                         {"client": "202", "vram": 7908852, "gtt": 1813716,
                          "requested_vram": 8617488, "requested_gtt": 1105080})

    def test_other_fds_are_ignored(self):
        self.assertIsNone(parse_fdinfo("pos:\t0\nflags:\t02\n"))

    def test_n_cpu_moe_12_has_requested_vram_living_in_gtt(self):
        # 8617488 - 7908852 KiB requested as VRAM but not resident there
        self.assertAlmostEqual(spilled_mib([parse_fdinfo(FDINFO_N12)]), 708636 / 1024)

    def test_fitting_config_spills_nothing_however_much_gtt_it_asks_for(self):
        # --swa-full asks for more GTT than --n-cpu-moe 14 does; that's not a spill.
        self.assertEqual(spilled_mib([parse_fdinfo(fdinfo(7, 7789596, 1362000,
                                                          7789596, 1362000))]), 0)

    def test_sums_distinct_clients_once(self):
        a = parse_fdinfo(fdinfo(1, 100, 0, 1124, 0))
        b = parse_fdinfo(fdinfo(2, 0, 0, 2048, 0))
        self.assertEqual(spilled_mib([a, a, b]), 3.0)

    def test_no_amd_counters_means_no_verdict(self):
        self.assertIsNone(spilled_mib([]))


class GttGrowth(unittest.TestCase):
    # With --load-mode none the CPU experts sit in ~6.2 GiB of pinned GTT from
    # startup, so a spill shows as GTT growing during the replay, not as GTT use.
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.set_mib(vram=7600, gtt=7200)

    def set_mib(self, vram, gtt):
        for key, mib in (("vram", vram), ("gtt", gtt)):
            Path(self.dir.name, f"mem_info_{key}_used").write_text(f"{mib * 2**20}\n")

    def sampler(self):
        return MemSampler(self.dir.name, lambda: None, interval=3600)

    def test_growth_is_the_peak_after_startup_over_the_startup_level(self):
        with self.sampler() as mem:
            mem.mark_startup()
            self.set_mib(vram=7700, gtt=7900)
        self.assertEqual((mem.gtt_startup, mem.gtt_growth), (7200, 700))

    def test_gtt_used_while_loading_is_not_growth(self):
        self.set_mib(vram=500, gtt=9000)  # model upload staging, before /health
        with self.sampler() as mem:
            self.set_mib(vram=7600, gtt=7200)
            mem.mark_startup()
        self.assertEqual((mem.gtt_startup, mem.gtt_growth), (7200, 0))

    def test_a_failing_last_sample_keeps_what_was_measured(self):
        with self.sampler() as mem:
            mem.mark_startup()
            self.set_mib(vram=7700, gtt=7900)
            mem.mark_startup()
            Path(self.dir.name, "mem_info_gtt_used").unlink()
        self.assertEqual((mem.gtt_startup, mem.gtt_growth), (7900, 0))

    def test_no_startup_mark_means_no_growth_verdict(self):
        with self.sampler() as mem:
            pass
        self.assertIsNone(mem.gtt_growth)


class SpillVerdict(unittest.TestCase):
    def test_requested_vram_living_in_gtt_is_a_spill(self):
        self.assertTrue(is_spill(spilled=692.0, gtt_growth=0.0))

    def test_gtt_growth_with_no_fdinfo_gap_is_requested_gtt_not_a_spill(self):
        # #15: every config, fitting or not, grew GTT by ~594 MiB over the
        # Phase 0 replay with a 0 MiB fdinfo gap: buffers asked for in GTT.
        self.assertFalse(is_spill(spilled=0.0, gtt_growth=594.0))

    def test_gtt_growth_is_the_fallback_when_fdinfo_is_missing(self):
        self.assertTrue(is_spill(spilled=None, gtt_growth=700.0))

    def test_small_jitter_is_not_a_spill(self):
        # configs that fit grew GTT by 2-4 MiB over a 16k-token prefill (#15)
        self.assertFalse(is_spill(spilled=4.0, gtt_growth=10.0))

    def test_a_marginal_spill_grows_gtt_by_tens_of_mib(self):
        # f16 KV, ub 1024, --n-cpu-moe 12: 32 MiB fdinfo gap, GTT +35 MiB (#15)
        self.assertTrue(is_spill(spilled=None, gtt_growth=35.0))

    def test_nothing_measured_is_not_a_spill(self):
        self.assertFalse(is_spill(spilled=None, gtt_growth=None))

    def test_reasons_name_the_signal_that_decided(self):
        self.assertEqual(spill_reasons(spilled=692.4, gtt_growth=19.0),
                         ["692 MiB of VRAM buffers placed in GTT"])
        self.assertEqual(spill_reasons(spilled=None, gtt_growth=700.0),
                         ["GTT grew 700 MiB during the replay (no fdinfo to tell why)"])
        self.assertEqual(spill_reasons(spilled=4.0, gtt_growth=None), [])


class Journal(unittest.TestCase):
    def test_reads_only_this_configs_lines_as_bare_messages(self):
        self.assertEqual(journal_cmd("llama-server", 1765500000.7),
                         ["journalctl", "-u", "llama-server", "--since", "@1765500000",
                          "-o", "cat", "--no-pager"])

    def test_saves_the_units_log_since_the_config_started(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "journal-a.log")
            save_journal(FakeService(ENV), 1765500000, path)
            self.assertEqual(path.read_text(), "log since 1765500000\n")

    def test_a_failing_journalctl_only_warns(self):
        # Saving the log must not turn a measured (or already failing) config into a
        # different failure.
        svc = FakeService(ENV)

        def broken(since):
            raise OSError("journalctl: no such unit")
        svc.journal = broken
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(err):
            path = Path(d, "journal-a.log")
            save_journal(svc, 1765500000, path)
            self.assertFalse(path.exists())
        self.assertIn("journal not saved", err.getvalue())


class ReplayPass(unittest.TestCase):
    """replay_session() against a local fake server: OpenCode's title request,
    aborted by the client after 2 tokens, then an agent turn."""

    FULL_DECODE_S = 50 * 0.02  # what the title request would take uncapped

    def replay(self, max_tokens):
        recs = [record(2, client_aborted=True), record(4)]
        with tempfile.TemporaryDirectory() as d, \
                fake_llama_server(default_tokens=50, token_delay=0.02) as (url, served), \
                contextlib.redirect_stderr(io.StringIO()):
            out = Path(d, "replay.jsonl")
            rows = replay_session(url, recs, out, max_tokens, "test")
            lines = [json.loads(l) for l in out.read_text().splitlines()]
        return served, lines, rows

    def test_uncapped_decode_pass_is_not_delayed_by_an_aborted_request(self):
        served, lines, rows = self.replay(None)
        self.assertEqual([s["tokens"] for s in served], [2, 50])
        self.assertLess(served[1]["arrived"] - served[0]["arrived"], self.FULL_DECODE_S / 2)
        self.assertEqual([l.get("abort_capped") for l in lines], [True, None])
        self.assertEqual([r["abort_capped"] for r in rows], [True, False])

    def test_capped_pass_uses_the_smaller_cap_for_aborted_requests_only(self):
        served, lines, _ = self.replay(8)
        self.assertEqual([s["body"]["max_tokens"] for s in served], [2, 8])
        self.assertEqual([l.get("abort_capped") for l in lines], [True, None])


class TurnReplay(unittest.TestCase):
    """replay_session() with Turns: the request that ended a user turn is
    replayed uncapped and seeded, later requests resend the answer it gave,
    and the user's reading time passes before the next turn."""

    def replay(self, recs, turns, stream=("Fresh", " answer.\n")):
        with tempfile.TemporaryDirectory() as d, answering_server(list(stream)) as (url, served), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            out = Path(d, "replay.jsonl")
            rows = replay_session(url, recs, out, 8, "test", turns)
            lines = [json.loads(l) for l in out.read_text().splitlines()]
        return served, lines, rows, err.getvalue()

    def test_the_turn_end_is_uncapped_and_seeded_and_the_rest_capped(self):
        served, lines, _, _ = self.replay(two_turns(), Turns(gap=0, seed=37))
        self.assertEqual([s["body"].get("max_tokens") for s in served], [8, None, 8, 8])
        self.assertEqual([s["body"].get("seed") for s in served], [None, 37, None, None])
        self.assertEqual(lines[1]["turn_answer"], "Fresh answer.\n")
        self.assertNotIn("turn_answer", lines[0])

    def test_later_requests_resend_the_replayed_answer(self):
        served, lines, _, _ = self.replay(two_turns(), Turns(gap=0, seed=37))
        for j in (2, 3):
            self.assertEqual(served[j]["body"]["messages"][4],
                             {"role": "assistant", "content": "Fresh answer.\n"})
            self.assertEqual(lines[j]["request"]["messages"][4]["content"], "Fresh answer.\n")

    def test_the_reading_time_passes_before_the_next_turn(self):
        served, _, _, _ = self.replay(two_turns(), Turns(gap=0.3, seed=37))
        self.assertGreaterEqual(served[2]["arrived"] - served[1]["arrived"], 0.3)
        self.assertLess(served[1]["arrived"] - served[0]["arrived"], 0.3)

    def test_a_turn_end_that_did_not_answer_keeps_the_recorded_answer(self):
        with tempfile.TemporaryDirectory() as d, \
                fake_llama_server() as (url, served), \
                contextlib.redirect_stderr(io.StringIO()) as err:  # stops at "length"
            replay_session(url, two_turns(), Path(d, "r.jsonl"), 8, "test",
                           Turns(gap=0, seed=1))
        self.assertEqual(served[2]["body"]["messages"][4], ANSWER)
        self.assertIn("did not end its turn", err.getvalue())

    def test_an_extra_turn_end_is_uncapped_with_a_gap_but_changes_nothing_after_it(self):
        recs = two_turns()
        served, lines, _, _ = self.replay(recs, Turns(gap=0.3, seed=37, extra=(0,)))
        self.assertIsNone(served[0]["body"].get("max_tokens"))
        self.assertGreaterEqual(served[1]["arrived"] - served[0]["arrived"], 0.3)
        self.assertEqual(served[1]["body"]["messages"], recs[1]["request"]["messages"])

    def test_no_reading_time_after_the_last_request(self):
        t0 = time.monotonic()
        self.replay(two_turns()[:1], Turns(gap=1.0, seed=37, extra=(0,)))
        self.assertLess(time.monotonic() - t0, 0.9)

    def test_without_turns_the_replay_is_unchanged(self):
        served, lines, _, _ = self.replay(two_turns(), None)
        self.assertEqual([s["body"].get("max_tokens") for s in served], [8] * 4)
        self.assertEqual(served[2]["body"]["messages"][4], ANSWER)
        self.assertFalse(any("turn_answer" in l for l in lines))


class TurnArgs(unittest.TestCase):
    """Bad turn options are refused before any service is touched."""

    def refused(self, *args):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()) as err:
            session = Path(d, "s.jsonl")
            session.write_text("".join(json.dumps(r) + "\n" for r in two_turns()))
            with self.assertRaises(SystemExit):
                config_ab_main(["--session", str(session), "--config", "a=",
                                "--out", d, *args])
        return err.getvalue()

    def test_prewarm_needs_a_turn_gap(self):
        self.assertIn("--prewarm needs --turn-gap", self.refused("--prewarm"))

    def test_turn_end_needs_a_turn_gap(self):
        self.assertIn("--turn-end needs --turn-gap", self.refused("--turn-end", "1"))

    def test_via_needs_a_turn_gap(self):
        self.assertIn("--via needs --turn-gap", self.refused("--via", "http://h:8081"))

    def test_via_and_prewarm_are_exclusive(self):
        self.assertIn("--via and --prewarm",
                      self.refused("--turn-gap", "0", "--prewarm", "--via", "http://h:8081"))

    def test_turn_end_must_name_a_request_of_the_session(self):
        for n in ("0", "5"):
            with self.subTest(n):
                self.assertIn("the session has requests 1-4",
                              self.refused("--turn-gap", "0", "--turn-end", n))


class ThroughPrewarmProxy(unittest.TestCase):
    def test_replays_through_the_proxy_and_logs_its_prewarms(self):
        with tempfile.TemporaryDirectory() as d, \
                answering_server(["Done."]) as (url, served), \
                contextlib.redirect_stderr(io.StringIO()):
            log = Path(d, "prewarm.jsonl")
            with through_prewarm_proxy(url, log) as proxied:
                self.assertNotEqual(proxied, url)
                replay_session(proxied, two_turns()[:1], Path(d, "r.jsonl"), 8, "test")
            events = [json.loads(l)["event"] for l in log.read_text().splitlines()]
        # The replayed request (which the fake answers in full), then the pre-warm's render.
        self.assertEqual([s["path"] for s in served],
                         ["/v1/chat/completions", "/apply-template"])
        # The fake can't render, so the one pre-warm fails, and is logged.
        self.assertEqual(events, ["prewarm_failed"])


class ReplayTarget(unittest.TestCase):
    def args(self, **kw):
        return type("A", (), {"prewarm": False, "via": None, **kw})()

    def test_the_server_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            with replay_target("http://s:8080", self.args(), Path(d), "a") as target:
                self.assertEqual(target, "http://s:8080")

    def test_a_running_proxy_with_via(self):
        with tempfile.TemporaryDirectory() as d:
            with replay_target("http://s:8080", self.args(via="http://s:8081"),
                               Path(d), "a") as target:
                self.assertEqual(target, "http://s:8081")
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_a_local_prewarm_proxy_with_prewarm(self):
        with tempfile.TemporaryDirectory() as d, answering_server(["Done."]) as (url, _), \
                contextlib.redirect_stderr(io.StringIO()):
            with replay_target(url, self.args(prewarm=True), Path(d), "a") as target:
                self.assertTrue(target.startswith("http://127.0.0.1:"))
                self.assertNotEqual(target, url)
            self.assertTrue(Path(d, "prewarm-a.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
