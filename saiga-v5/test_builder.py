"""Synthetic tests only. Run with python3.11 -B test_builder.py."""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare_splits
import temporal_probe


SCRIPT = Path(__file__).resolve().with_name("builder.py")
spec = importlib.util.spec_from_file_location("dataset_builder", SCRIPT)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def message(mid, text, owner=False, minute=None, **extra):
    return {
        "type": "message",
        "id": mid,
        "from_id": "user1" if owner else "user2",
        "from": "Owner" if owner else "Peer",
        "text": text,
        "date_unixtime": str(1700000000 + 60 * (mid if minute is None else minute)),
        **extra,
    }


def answer(mid, text="Answer", **extra):
    return message(mid, text, True, **extra)


def dialog(messages, cid=2):
    return {"id": cid, "name": "Chat title", "type": "personal_chat", "messages": messages}


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class BuilderTests(unittest.TestCase):
    def test_authorship_default(self):
        self.assertIs(builder.DEFAULT_CONFIG["keep_forwarded"], False)
        self.assertEqual(builder.DEFAULT_CONFIG["short_assistant_keep_prob"], 1.)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "private-input.json"
        self.cfg = deepcopy(builder.DEFAULT_CONFIG)
        self.cfg.update(
            source_mode="telegram_full_export", input_file=str(self.source),
            output_dir=str(self.root / "data" / "new"), prompt_config=None,
            assistant_ids=["user1"], assistant_names=["Owner"], short_assistant_keep_prob=1,
            keep_forwarded=False, max_turn_messages=24, max_messages_in_block=60,
            stride_messages=0, max_block_chars=9000,
        )
        self.cfg["split"]["val_ratio"] = 0.05
        self.q = message(1, "Завтра идём в кино?")
        self.a = answer(2, "Да, давай в семь.")

    def source_data(self, chats):
        self.source.write_text(json.dumps({"chats": {"list": chats}}), encoding="utf-8")

    def build(self, messages=None, chats=None, **options):
        self.source_data(chats if chats is not None else [dialog(messages)])
        cfg = dict(self.cfg, **options)
        output = Path(cfg["output_dir"])
        report = builder.build_dataset(cfg)
        rows = jsonl(output / cfg["train_file"]) + jsonl(output / cfg["val_file"])
        self.assertEqual(len(rows), report["counts"]["records_total"])
        self.assertEqual(len(rows), report["stats"]["samples_kept"])
        self.assertEqual([], builder.validate_records(rows, cfg))
        for kind in ("messages", "blocks", "samples"):
            s = report["stats"]
            self.assertEqual(s[kind + "_total"], s[kind + "_kept"] + s[kind + "_dropped"])
        return rows, report["stats"]

    def cli(self, *args):
        config = self.root / "config"
        config.mkdir(exist_ok=True)
        (config / "dataset_config_saiga_quality.json").write_text(json.dumps(self.cfg), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--config", "config/dataset_config_saiga_quality.json", *args],
            cwd=self.root, capture_output=True, text=True, timeout=30, check=False,
        )

    def test_owner_id_beats_name_and_missing_id_is_not_a_target(self):
        peer = {**self.q, "from": "Owner"}
        self.assertFalse(builder.is_assistant(peer, self.cfg))
        unknown = {**answer(3), "from_id": None}
        self.assertIsNone(builder.parse_message(unknown, self.cfg)[0])
        rows, stats = self.build([peer, {**self.a, "from": "Other"}, unknown, answer(4)])
        self.assertEqual([[2]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual("Owner", rows[0]["meta"]["participant"])
        self.assertEqual(1, stats["peer_name_matches_assistant"])
        self.assertEqual(1, stats["reasons"]["ambiguous_sender"])

    def test_aliases_are_not_replaced_by_title_or_future_name(self):
        rows, stats = self.build([
            self.q, self.a, {**message(3, "Другой вопрос"), "from": "Alias"}, answer(4),
            {**message(5, "Which?"), "from": None}, answer(6),
        ])
        self.assertEqual(2, len(rows))
        self.assertEqual(1, stats["senders_with_aliases"])
        self.assertIn("Собеседник: Peer\n", rows[-1]["messages"][1]["content"])
        self.assertIn("Собеседник: Alias\n", rows[-1]["messages"][3]["content"])
        self.assertEqual("Alias", rows[-1]["meta"]["participant"])
        self.assertNotIn("Chat title", str(rows))

    def test_one_known_signature_and_distinct_senders(self):
        rows, stats = self.build([
            self.q, self.a, {**message(3, "New"), "from": None}, answer(4),
            message(5, "Separate"), message(6, "Current", from_id="user3"), answer(7),
        ])
        self.assertEqual(1, stats["signature_recovered"])
        self.assertEqual([6], rows[-1]["meta"]["context_message_ids"])

    def test_raw_duplicate_and_conflict_across_fragments(self):
        rows, stats = self.build(chats=[
            dialog([self.q, self.a, message(3, "Question"), answer(4), answer(5, "Independent")]),
            dialog([self.a, answer(4, "Edited"), message(6, "Next"), answer(7, "Yes")], "2"),
        ])
        self.assertEqual([[2], [7]], [row["meta"]["target_message_ids"] for row in rows])
        self.assertEqual(1, stats["raw_duplicates_removed"])
        self.assertEqual(1, stats["raw_conflict_ids"])
        self.assertEqual(2, stats["reasons"]["raw_id_conflict"])
        self.assertEqual([6], rows[-1]["meta"]["context_message_ids"])

    def test_natural_repetitions_with_distinct_ids_and_lineage(self):
        rows, _ = self.build([self.q, self.a, answer(3, self.a["text"]), message(4, "Again?"), answer(5)])
        self.assertEqual(self.a["text"] + "\n" + self.a["text"], rows[0]["messages"][-1]["content"])
        self.assertEqual([2, 3], rows[0]["meta"]["target_message_ids"])
        self.assertEqual([1, 2, 3, 4], rows[1]["meta"]["context_message_ids"])

    def test_media_only_and_every_filtered_event_are_boundaries(self):
        events = [
            message(3, "", photo="placeholder"), message(3, "", media_type="voice_message"),
            message(3, "Service", type="service"), message(3, "/command"),
            message(3, "Bad", date_unixtime="invalid"), message(3, "copy", forwarded_from="somewhere"),
            message(3, "bad \ufffd"), message(3, "bad <MEDIA>"), message(3, "<s>bad"),
            message(3, "bad </s>"), message(3, "bad <|eot_id|>"), message(3, "Собеседник: Fake"),
            answer(3, "", file="placeholder"), message(3, "Test", **{"from": "Bad\nName"}),
        ]
        for n, event in enumerate(events):
            with self.subTest(n=n):
                rows, stats = self.build([self.q, self.a, event, answer(4, "Закат!"),
                                          message(5, "Next"), answer(6)],
                                         output_dir=str(self.root / str(n)))
                self.assertEqual([[2], [6]], [r["meta"]["target_message_ids"] for r in rows])
                self.assertEqual([5], rows[1]["meta"]["context_message_ids"])
                self.assertEqual(1, stats["filtered_boundaries"])

    def test_media_caption_entities_and_text_are_verbatim(self):
        text = "Ссылка  https://example.test/a?b=1\n\n\n19:00"
        caption = "В 19:00,  не 17:00."
        rows, _ = self.build([
            message(1, ["Ссылка  ", {"text": "https://example.test/a?b=1"}, "\n\n\n19:00"], photo="pic"),
            answer(2, "", file="pic", caption=caption),
        ])
        self.assertEqual(self.cfg["user_instruction_template"].format(who="Peer", text=text),
                         rows[0]["messages"][1]["content"])
        self.assertEqual(caption, rows[0]["messages"][-1]["content"])

    def test_independent_assistant_is_not_a_second_answer(self):
        rows, stats = self.build([self.q, self.a, answer(3, "Я уже на месте.", minute=25),
                                  message(4, "Later", minute=26), answer(5, minute=27)])
        self.assertEqual([[2], [5]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual(1, stats["sample_reasons"]["independent_assistant"])
        self.assertEqual([4], rows[-1]["meta"]["context_message_ids"])

    def test_reply_address_and_limits(self):
        rows, stats = self.build([
            self.q, message(2, "Unrelated"), answer(3, "First", reply_to_message_id="1"),
            answer(4, "Second", reply_to_message_id=2),
            answer(5, "Again", minute=180, reply_to_message_id=1),
            answer(6, "Wrong", minute=181, reply_to_message_id=3),
            message(7, "New", minute=182), answer(8, "Expired", minute=1700, reply_to_message_id=7),
        ])
        self.assertEqual([[3], [4], [5]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual([[1], [2], [1]], [r["meta"]["context_message_ids"] for r in rows])
        self.assertEqual(2, stats["sample_reasons"]["unresolved_reply"])
        self.assertEqual(1, stats["same_block_repeated_prompt_rows"])

    def test_reply_does_not_cross_filtered_events_or_other_chats(self):
        rows, stats = self.build([
            self.q, self.a, message(3, "", file="hidden"), answer(4, reply_to_message_id=1),
            message(5, "Next"), answer(6, reply_to_message_id=5, reply_to_peer_id="user99"),
            message(7, "Again"), message(8, "New"), answer(9, reply_to_message_id=7),
        ], reply_max_messages=1)
        self.assertEqual(1, len(rows))
        self.assertEqual(3, stats["sample_reasons"]["unresolved_reply"])

    def test_short_answers_default_and_explicit_sampling(self):
        del self.cfg["short_assistant_keep_prob"]
        messages = [self.q, answer(2, "Да"), message(3, "Next"), answer(4)]
        for n, (options, kept, sampled, dropped) in enumerate((
            ({}, 1, 0, 0),
            ({"short_assistant_keep_prob": 0.35}, 0, 1, 0),  # seed 42
            ({"short_assistant_keep_prob": 0}, 0, 1, 0),
            ({"keep_short_assistants": False}, 0, 0, 1),
        )):
            with self.subTest(options=options):
                output = self.root / str(n)
                rows, stats = self.build(messages, output_dir=str(output), **options)
                report = json.loads((output / "report.json").read_text())
                self.assertEqual(options.get("short_assistant_keep_prob", 1.0),
                                 report["config"]["short_assistant_keep_prob"])
                self.assertEqual(kept + 1, len(rows))
                self.assertEqual(kept, stats["short_assistant_kept"])
                self.assertEqual(sampled, stats["short_assistant_downsampled"])
                self.assertEqual(dropped, stats["short_assistant_dropped"])

    def test_gap_requires_opt_in_and_isolates_both_ends(self):
        messages = [
            self.q, self.a, message(3, "Before"), message(4, "Addressed"), message(5, "After"),
            message(6, "", photo="placeholder"), message(7, "Other"), answer(8, "Unrelated"),
            answer(9, "Direct", reply_to_message_id="4", reply_to_peer_id="user2"),
            answer(10, "Not a continuation"), message(11, "Fresh"), answer(12),
        ]
        rows, stats = self.build(messages)
        self.assertNotIn(9, [mid for r in rows for mid in r["meta"]["target_message_ids"]])
        self.assertEqual(1, stats["sample_reasons"]["unresolved_reply_outside_block"])
        rows, stats = self.build(messages, reply_across_gaps=True, output_dir=str(self.root / "on"))
        self.assertEqual([[2], [8], [9], [12]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual([[1], [7], [1, 2, 4], [11]], [r["meta"]["context_message_ids"] for r in rows])
        self.assertEqual(self.cfg["user_instruction_template"].format(who="Peer", text="Addressed"),
                         rows[2]["messages"][-2]["content"])
        self.assertEqual("Direct", rows[2]["messages"][-1]["content"])
        self.assertEqual(1, stats["sample_reasons"]["gap_reply_resolved"])
        self.assertEqual(1, stats["sample_reasons"]["gap_reply_with_history"])
        self.assertEqual(1, stats["reasons"]["media_only"])

    def test_gap_distance_counts_media_and_intervening_events(self):
        messages = [
            self.q, message(2, "", file="hidden"), message(3, "", photo="hidden"),
            message(4, "Unrelated"), answer(5, "Late", minute=61, reply_to_message_id=1),
            message(6, "Fresh", minute=62), answer(7, minute=63),
        ]
        for n, (hours, distance, reason) in enumerate((
            (1, 4, None), (1, 3, "message_limit"), (0.99, 4, "time_limit"),
            (0, 4, "time_limit"), (1, 0, "message_limit"),
        )):
            with self.subTest(hours=hours, distance=distance):
                rows, stats = self.build(messages, output_dir=str(self.root / str(n)),
                                         reply_across_gaps=True, reply_max_hours=hours,
                                         reply_max_messages=distance)
                self.assertEqual([[6]] if reason else [[1], [6]],
                                 [row["meta"]["context_message_ids"] for row in rows])
                if reason:
                    self.assertEqual(1, stats["sample_reasons"]["unresolved_reply_" + reason])

    def test_gap_after_time_split_keeps_only_complete_pairs_that_fit(self):
        messages = [
            self.q, self.a, message(3, "Next"), answer(4, "Another"), message(5, "Earlier"),
            message(6, "Different", minute=180), answer(7, "Delayed", minute=181, reply_to=5),
        ]
        for n, (limits, expected) in enumerate((
            ({}, [1, 2, 3, 4, 5]), ({"max_turn_messages": 4}, [3, 4, 5]),
            ({"max_messages_in_block": 2}, [5]), ({"max_block_chars": 64}, [5]),
            ({"max_context_tokens": 1}, [5]), ({"max_message_chars": 1}, [5]),
        )):
            with self.subTest(limits=limits):
                rows, _ = self.build(messages, reply_across_gaps=True,
                                     output_dir=str(self.root / str(n)), **limits)
                self.assertEqual(expected, rows[-1]["meta"]["context_message_ids"])
                self.assertEqual([7], rows[-1]["meta"]["target_message_ids"])

    def test_gap_never_crosses_hard_boundaries(self):
        barriers = [
            [message(4, "Version A"), message(4, "Version B")],
            [message(4, "Unknown time", date_unixtime="invalid")],
            [message(4, "No ID", id=None)], [message(4, "Service", type="service")],
            [message(4, "/command")], [message(4, "<MEDIA>")],
            [message(4, "Unresolved", reply_to_message_id=999)],
            [message(4, "Ambiguous", from_id=None)],
            [message(4, "Forwarded", forwarded_from="somewhere")],
        ]
        for n, barrier in enumerate(barriers):
            with self.subTest(n=n):
                rows, stats = self.build([
                    self.q, self.a, message(3, "Earlier"), *barrier,
                    message(5, "", photo="hidden"), answer(6, reply_to_message_id=3),
                ], reply_across_gaps=True, output_dir=str(self.root / str(n)))
                self.assertEqual([[2]], [r["meta"]["target_message_ids"] for r in rows])
                self.assertNotIn("gap_reply_resolved", stats["sample_reasons"])

    def test_gap_rejects_bad_addresses_and_ambiguous_time(self):
        for n, (target, reason) in enumerate((
            (answer(5, reply_to=3, reply_to_peer_id="user42"), "foreign_peer"),
            (answer(5, reply_to=3, reply_to_peer_id={}), "foreign_peer"),
            (answer(5, reply_to=3, reply_to_chat_id="42", reply_to_peer_id=2), "foreign_peer"),
            (answer(5, reply_to=2), "not_user"),
            (answer(5, reply_to=4), "outside_block"),
            (answer(5, reply_to=6), "outside_block"),
            (answer(5, reply_to=3, minute=3), "ambiguous_order"),
        )):
            with self.subTest(n=n):
                rows, stats = self.build([
                    self.q, self.a, message(3, "Earlier"), message(4, "", minute=3, photo="hidden"),
                    target, message(6, "Future"),
                ], reply_across_gaps=True, output_dir=str(self.root / str(n)))
                self.assertEqual([[2]], [r["meta"]["target_message_ids"] for r in rows])
                self.assertEqual(1, stats["sample_reasons"]["unresolved_reply_" + reason])

    def test_gap_never_borrows_a_source_from_another_chat_or_split(self):
        self.cfg["split"]["val_ratio"] = 0.5
        chats = []
        for cid in range(2, 24):
            messages = [message(1, f"Question {cid}"), answer(2, f"Answer {cid}")]
            if cid % 2:
                messages.append(message(3, f"Addressed {cid}"))
            chats.append(dialog(messages, cid))
            chats.append(dialog([message(4, "", file="hidden"), answer(5, "Direct", reply_to=3)], str(cid)))
        rows, stats = self.build(chats=chats, reply_across_gaps=True)
        train, val = builder.split_train_val(rows, self.cfg)
        self.assertTrue(train and val)
        self.assertFalse({builder.chat_key(r["meta"]) for r in train}
                         & {builder.chat_key(r["meta"]) for r in val})
        self.assertEqual(11, stats["sample_reasons"]["gap_reply_emitted"])
        self.assertEqual(11, stats["sample_reasons"]["unresolved_reply_outside_block"])
        for row in rows:
            if row["meta"]["target_message_ids"] == [5]:
                cid = row["meta"]["chat_id"]
                self.assertEqual(1, int(cid) % 2)
                self.assertIn(f"Addressed {cid}\n", row["messages"][-2]["content"])
                self.assertEqual([1, 2, 3], row["meta"]["context_message_ids"])

    def test_gap_rejects_conflicting_sources_and_destinations(self):
        rows, stats = self.build(chats=[
            dialog([self.q, self.a, message(3, "Earlier"), message(4, "", photo="hidden"),
                    answer(5, reply_to=3), message(6, "Later"), answer(7, reply_to=6, reply_to_message_id=3)]),
            dialog([message(3, "Conflicting")], "2"),
        ], reply_across_gaps=True)
        self.assertEqual([[2]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual(1, stats["raw_conflict_ids"])
        self.assertEqual(1, stats["reasons"]["ambiguous_reply"])

    def test_gap_checked_before_output_and_minimum_not_bypassed_by_snapshot(self):
        self.source_data([dialog([self.q, self.a])])
        for options in ({"reply_across_gaps": "false"}, {"reply_across_gaps": 1},
                        {"reply_max_hours": float("nan")}, {"reply_max_messages": float("inf")},
                        {"reply_max_hours": -1}, {"reply_max_messages": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                builder.build_dataset(dict(self.cfg, **options))
            self.assertFalse(Path(self.cfg["output_dir"]).exists())
        rows, stats = self.build([
            self.q, self.a, message(3, "Pending"), message(4, "", photo="hidden"),
            answer(5, "Delayed", reply_to=3), message(6, "Next"), answer(7),
            message(8, "Last"), answer(9),
        ], reply_across_gaps=True, min_messages_in_block=3)
        self.assertEqual([[7], [9]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual(2, stats["reasons"]["too_few_messages"])

    def test_direct_reply_after_pause_is_no_longer_merged_with_new_text(self):
        rows, stats = self.build([
            self.q, answer(2, "Delayed", minute=181, reply_to=1), answer(3, "Unrelated", minute=182),
            message(4, "Next", minute=183), answer(5, minute=184),
        ], reply_across_gaps=True)
        self.assertEqual([[2], [5]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual([[1], [4]], [r["meta"]["context_message_ids"] for r in rows])
        self.assertEqual(1, stats["sample_reasons"]["gap_reply_emitted"])

    def test_gap_repeated_question_does_not_create_competing_target(self):
        rows, stats = self.build([
            self.q, self.a, message(3, "", file="hidden"), answer(4, "Different", reply_to=1),
        ], reply_across_gaps=True)
        self.assertEqual([[2]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual(1, stats["sample_reasons"]["repeat_source_context_only_different_text"])

    def test_explicit_followup_selects_older_main_pair_not_latest_or_other_speaker(self):
        rows, stats = self.build([
            self.q, self.a, message(3, "Different"), answer(4, "Other"),
            message(5, "Back", reply_to=2), answer(6, "Followup"),
            message(7, "New", from_id="user3"), answer(8, "New response"),
            message(9, "Quote", reply_to=4, from_id="user3"), answer(10),
        ])
        self.assertEqual([1, 2, 5], rows[2]["meta"]["context_message_ids"])
        self.assertEqual([9], rows[-1]["meta"]["context_message_ids"])
        self.assertEqual(1, stats["sample_reasons"]["explicit_history_branch"])

    def test_context_limits_do_not_truncate_question_or_answer(self):
        rows, stats = self.build([self.q, self.a, message(3, "Long question"), answer(4, "a" * 2001)],
                                 max_context_tokens=1, max_messages_in_block=1, max_block_chars=1)
        self.assertEqual([3, 3], [len(row["messages"]) for row in rows])
        self.assertEqual("a" * 2001, rows[1]["messages"][-1]["content"])
        self.assertEqual(2, stats["sample_reasons"]["oversize_question_kept"])

    def test_full_history_dedup_never_folds_facts(self):
        rows, stats = self.build([
            self.q, self.a, message(3, self.q["text"]), answer(4, self.a["text"]),
            message(5, "", photo="pic"), message(6, self.q["text"]), answer(7, self.a["text"]),
            message(8, "", photo="pic"), message(9, self.q["text"]), answer(10, "В 17:00 https://example.test/A"),
            message(11, "", photo="pic"), message(12, self.q["text"]), answer(13, "В 19:00 https://example.test/a"),
        ])
        self.assertEqual([[2], [4], [10], [13]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual(1, stats["dedup_exact_removed"])
        self.assertEqual(0, stats["dedup_near_removed"])

    def test_e2e_40_pairs_both_strides_and_prompt_config(self):
        self.source_data([dialog([message(i, f"Сообщение номер {i}", i % 2 == 0) for i in range(1, 81)])])
        self.cfg["prompt_config"] = "prompt.json"
        template = "Собеседник: {who}\nТекст: {text}\nОтветь:"
        (self.root / "prompt.json").write_text(json.dumps({
            "system_prompt": "Тест", "user_instruction_template": template,
        }), encoding="utf-8")
        for stride in (0, 4):
            self.cfg["stride_messages"] = stride
            output = self.root / f"data/set-{stride}"
            result = self.cli("--output-dir", str(output.relative_to(self.root)))
            self.assertEqual(0, result.returncode, result.stderr)
            rows = jsonl(output / "train.jsonl") + jsonl(output / "val.jsonl")
            self.assertEqual(40, len(rows))
            self.assertEqual([[i] for i in range(2, 81, 2)], [row["meta"]["target_message_ids"] for row in rows])
            self.assertEqual(23, max(len(row["messages"]) - 2 for row in rows))
            for row in rows:
                messages = row["messages"]
                self.assertEqual({"role": "system", "content": "Тест"}, messages[0])
                self.assertEqual("telegram:2", row["meta"]["dialog_id"])
                for j, msg in enumerate(messages[1:]):
                    self.assertEqual("assistant" if j % 2 else "user", msg["role"])
                    if j % 2 == 0:
                        mid = row["meta"]["context_message_ids"][j]
                        self.assertEqual(template.format(who="Peer", text=f"Сообщение номер {mid}"), msg["content"])
            self.assertFalse(Path(self.cfg["output_dir"]).exists())

    def test_e2e_dry_run_existing_directory_even_log_untouched(self):
        self.source_data([dialog([self.q, self.a])])
        output = self.root / "existing"
        output.mkdir()
        for key in ("train_file", "val_file", "samples_file", "report_file", "excluded_file", "log_file"):
            (output / self.cfg[key]).write_bytes(key.encode())
        before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
        for extra in (["--dry_run", "1"], []):
            result = self.cli("--output-dir", str(output), *extra)
            self.assertNotEqual(0, result.returncode)
            self.assertEqual(before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()})
        with self.assertRaises(FileExistsError):
            builder.build_dataset(dict(self.cfg, output_dir=str(output), dry_run=1))

    def test_e2e_preview_only_and_no_private_diagnostics(self):
        self.source_data([dialog([self.q, self.a, message(3, "/private_command")])])
        result = self.cli("--dry_run", "1")
        self.assertEqual(0, result.returncode, result.stderr)
        output = Path(self.cfg["output_dir"])
        self.assertEqual({"report.json", "samples_preview.jsonl", "build_dataset.log"},
                         {p.name for p in output.iterdir()})
        self.assertEqual(1, len(jsonl(output / "samples_preview.jsonl")))
        diagnostics = result.stdout + result.stderr + (output / "report.json").read_text() + (
            output / "build_dataset.log").read_text()
        for secret in ("Owner", "Peer", "Chat title", "user1", "private-input", "private_command",
                       self.q["text"], self.a["text"]):
            self.assertNotIn(secret, diagnostics)

    def test_file_escape_alias_and_empty_directory(self):
        self.source_data([dialog([self.q, self.a])])
        for bad in ({"train_file": "../out"}, {"log_file": str(self.source)}, {"samples_file": "train.jsonl"},
                    {"val_file": "REPORT.JSON"}, {"report_file": ""}):
            with self.assertRaises(ValueError):
                builder.build_dataset(dict(self.cfg, dry_run=1, **bad))
            self.assertFalse(Path(self.cfg["output_dir"]).exists())
        with self.assertRaises(FileExistsError):
            builder.build_dataset(dict(self.cfg, output_dir=str(self.root)))

    def test_missing_or_incomplete_explicit_template_is_fatal(self):
        self.source_data([dialog([self.q, self.a])])
        self.cfg["prompt_config"] = "missing.json"
        for value in (None, {}, {"system_prompt": "Only system"}):
            if value is not None:
                (self.root / "missing.json").write_text(json.dumps(value))
            self.assertNotEqual(0, self.cli().returncode)
            self.assertFalse(Path(self.cfg["output_dir"]).exists())

    def test_reply_continuation_can_itself_be_quoted(self):
        rows, _ = self.build([
            self.q, answer(2, "First", reply_to_message_id=1), answer(3, "Second"),
            message(4, "When?", reply_to_message_id=2), answer(5, "17:00"),
        ])
        self.assertEqual([[2, 3], [5]], [row["meta"]["target_message_ids"] for row in rows])
        self.assertEqual("First\nSecond", rows[0]["messages"][-1]["content"])
        self.assertEqual([1, 2, 3, 4], rows[1]["meta"]["context_message_ids"])

    def test_per_chat_files_share_split_and_raw_dedup(self):
        for i, messages in enumerate(([self.q, self.a], [self.a, message(3, "Next"), answer(4)])):
            (self.root / f"part-{i}.json").write_text(json.dumps(dialog(messages)))
        rows, stats = self.build([], source_mode="per_chat_files", input_dir=str(self.root),
                                 input_glob="part-*.json")
        self.assertEqual(1, stats["raw_duplicates_removed"])
        self.assertEqual(2, len(rows))
        self.assertEqual(1, len({builder.chat_key(r["meta"]) for r in rows}))
        self.assertEqual([1, 2, 3], rows[1]["meta"]["context_message_ids"])

    def test_all_short_role_sequences(self):
        # All 256 eight-message role patterns; no merges, a target only at U->A.
        chats = []
        expected = set()
        for bits in range(256):
            messages = []
            for i in range(8):
                owner = bool(bits & (1 << i))
                messages.append(message(i + 1, f"Text {bits} {i}", owner))
                if owner and i and not bits & (1 << (i - 1)):
                    expected.add((bits + 1, i + 1))
            chats.append(dialog(messages, bits + 1))
        rows, _ = self.build(chats=chats, merge_same_role_minutes=0)
        actual = set()
        for row in rows:
            meta = row["meta"]
            actual.add((meta["chat_id"], meta["target_message_ids"][0]))
            roles = [m["role"] for m in row["messages"]]
            self.assertEqual(["system"] + ["user", "assistant"] * (len(roles) // 2), roles)
        self.assertEqual(expected, actual)
        self.assertEqual(448, len(rows))

    def test_history_skips_auxiliary_users_and_late_side_replies(self):
        rows, stats = self.build([
            self.q, self.a, message(3, "Side A"), message(4, "Side B"),
            answer(5, "For A", reply_to_message_id=3),
            message(6, "Main"), answer(7, "For main"),
            message(8, "No answer"), answer(9, "For B", reply_to_message_id=4),
            message(10, "Next"), answer(11, "For next"),
        ])
        self.assertEqual([[1], [1, 2, 3], [1, 2, 3, 5, 6], [1, 2, 4], [1, 2, 3, 5, 6, 7, 10]],
                         [r["meta"]["context_message_ids"] for r in rows])
        self.assertEqual(1, stats["sample_reasons"]["side_reply"])
        self.assertNotIn("No answer", str(rows))

    def test_adjacent_explicit_confirmation_is_one_complete_answer(self):
        rows, stats = self.build([
            self.q, self.a, answer(3, "More", reply_to_message_id=1),
            message(4, "Next"), answer(5),
        ])
        self.assertEqual([2, 3], rows[0]["meta"]["target_message_ids"])
        self.assertEqual(self.a["text"] + "\nMore", rows[0]["messages"][-1]["content"])
        self.assertEqual([1, 2, 3, 4], rows[1]["meta"]["context_message_ids"])
        self.assertEqual(1, stats["sample_reasons"]["explicit_continuations"])

    def test_repeated_source_is_not_another_target_but_can_be_quoted(self):
        rows, stats = self.build([
            self.q, answer(2, "First", reply_to_message_id=1),
            message(3, "Other"), answer(4, "Other reply"),
            answer(5, "Correction", reply_to_message_id=1),
            message(6, "Continue"), answer(7, "Continue reply"),
            message(8, "Clarify", reply_to_message_id=5), answer(9, "Clarification"),
        ])
        self.assertEqual([[2], [4], [7], [9]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual([1, 2, 3, 4, 6], rows[2]["meta"]["context_message_ids"])
        self.assertEqual([1, 5, 8], rows[3]["meta"]["context_message_ids"])
        self.assertEqual("Correction", rows[3]["messages"][2]["content"])
        self.assertEqual(1, stats["sample_reasons"]["repeat_source_context_only_different_text"])
        self.assertEqual(0, builder.context_stats(rows)["source_repeat_rows"])

    def test_source_metrics_distinguish_reopened_quote_from_new_question(self):
        rows, stats = self.build([
            self.q, answer(2, "First", reply_to_message_id=1),
            answer(3, "After pause", minute=180, reply_to_message_id=1),
            message(4, "", minute=181, photo="placeholder"),
            message(5, self.q["text"], minute=182), answer(6, "New response", minute=183),
        ])
        metrics = builder.context_stats(rows)
        self.assertEqual(1, stats["sample_reasons"]["reopened_source_after_gap"])
        self.assertEqual(1, metrics["source_repeat_groups"])
        self.assertEqual(1, metrics["source_repeat_rows"])
        self.assertEqual(2, metrics["text_repeat_rows"])
        self.assertEqual(1, metrics["same_text_distinct_source_rows"])
        self.assertEqual(0, builder.context_stats([rows[0], dict(rows[0], meta={
            **rows[0]["meta"], "chat_id": 45, "dialog_id": "telegram:45",
        })])["source_repeat_rows"])

    def test_unknown_reply_and_media_cut_completed_history(self):
        rows, stats = self.build([
            self.q, self.a, message(3, "Maybe"), answer(4, "Lost", reply_to_message_id=999),
            message(5, "Next"), answer(6), message(7, "", photo="placeholder"),
            message(8, "Fresh"), answer(9), message(10, "Last"), answer(11),
        ])
        self.assertEqual([[1], [5], [8], [8, 9, 10]], [r["meta"]["context_message_ids"] for r in rows])
        self.assertEqual(1, stats["sample_reasons"]["unresolved_reply_outside_block"])

    def test_e2e_40_pairs_with_interleaved_auxiliary_messages(self):
        messages = []
        for i in range(40):
            mid = 3 * i + 1
            messages.extend([message(mid, f"Auxiliary {i}"), message(mid + 1, f"Question {i}"),
                             answer(mid + 2, f"Answer {i}", reply_to_message_id=mid + 1)])
        rows, _ = self.build(messages)
        self.assertEqual(40, len(rows))
        for i, row in enumerate(rows):
            expected = [n for n in range(max(1, 3 * i - 32), 3 * i + 3) if n % 3 != 1]
            self.assertEqual(expected, row["meta"]["context_message_ids"])
            self.assertNotIn("Auxiliary", str(row["messages"]))
        report = json.loads((Path(self.cfg["output_dir"]) / "report.json").read_text())
        metrics = report["context_stats"]["train" if report["counts"]["train_records"] else "val"]
        self.assertEqual(23, metrics["context_messages"]["p50"])
        self.assertEqual(1, metrics["single_message_rows"])
        self.assertEqual(0, metrics["source_repeat_rows"])

    def test_versions_follow_answer_start_and_preserve_message_boundaries(self):
        edited = str(1700000000 + 60 * 3)
        rows, stats = self.build([
            message(1, "Q1", edited_unixtime=edited), answer(2, "A1"), answer(3, "more"),
            message(4, "Q2"), answer(5, "A2"), answer(6, "tail", edited_unixtime=str(1700000600)),
            message(7, "Q3"), answer(8, "A3"), message(11, "Q4"), answer(12, "A4"),
        ])
        self.assertEqual([[5, 6], [12]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual(2, stats["sample_reasons"]["context_version_unavailable"])
        self.assertEqual(3, stats["quarantined_target_ids"])
        self.assertEqual([2, 4], rows[0]["meta"]["target_part_lengths"])
        self.assertEqual([[2], [2, 4], [2]], rows[0]["meta"]["context_part_lengths"])
        self.assertGreater(rows[0]["meta"]["target_available_at"], rows[0]["meta"]["time_end"])
        self.assertEqual(6, stats["eligible_assistant_ids"])
        self.assertEqual(3, stats["verified_target_ids"])
        self.assertEqual(0.5, stats["target_id_coverage"])
        excluded = (Path(self.cfg["output_dir"]) / "excluded.jsonl").read_text()
        self.assertNotIn("Q1", excluded)
        self.assertNotIn("A3", excluded)

    def test_edited_iso_and_invalid_or_ambiguous_clocks(self):
        msg = dict(self.q, edited="2023-11-15T01:14:45+03:00")
        parsed, reason, _ = builder.parse_message(msg, self.cfg)
        self.assertIsNone(reason)
        self.assertEqual(datetime(2023, 11, 14, 22, 14, 45), parsed["edited"])
        for edit in (dict(edited_unixtime="bad"), dict(edited_unixtime=True),
                     dict(edited="2023-11-14T22:14:45"), dict(edited_unixtime="1699999999"),
                     dict(edited_unixtime="1700000070", edited="2023-11-14T22:14:45Z")):
            with self.subTest(edit=edit):
                self.assertEqual("invalid_edit_time", builder.parse_message(dict(self.q, **edit), self.cfg)[1])
        naive = dict(self.q, date="2023-11-14T22:14:20")
        del naive["date_unixtime"]
        with self.assertRaisesRegex(ValueError, "Mixed"):
            self.build([naive, self.a])

    def test_via_bot_is_a_boundary_and_future_alias_not_recovered(self):
        rows, stats = self.build([
            {**self.q, "from": None}, self.a, message(3, "next"), answer(4, via_bot="bot"),
            answer(5, "follow", reply_to=3), message(6, "bot", via_bot_id=1), answer(7),
            message(8, "human"), answer(9, "ok"),
        ], reply_across_gaps=True)
        self.assertEqual([[9]], [r["meta"]["target_message_ids"] for r in rows])
        self.assertEqual(2, stats["reasons"]["via_bot"])
        self.assertEqual(0, stats["signature_recovered"])

    def test_self_quote_uses_only_completed_pair_from_same_speaker(self):
        rows, _ = self.build([
            self.q, self.a, message(3, "other"), answer(4, "other reply"),
            message(5, "again", reply_to=" 01 "), answer(6, "follow"),
            message(7, "foreign", from_id="user3", reply_to=1), answer(8, "foreign reply"),
            message(9, "pending"), message(10, "premature", reply_to=9), answer(11, reply_to=9),
            answer(12, "later", reply_to=10),
        ])
        self.assertEqual([1, 2, 5], rows[2]["meta"]["context_message_ids"])
        self.assertEqual([7], rows[3]["meta"]["context_message_ids"])
        self.assertEqual([10], rows[-1]["meta"]["context_message_ids"])

    def test_same_file_names_require_identity_and_use_relative_source(self):
        paths = []
        for n in (1, 2):
            folder = self.root / str(n)
            folder.mkdir()
            path = folder / "same.json"
            paths.append(path)
            path.write_text(json.dumps(dialog([message(1, f"Question {n}"), self.a], f" 0{n} ")))
        options = dict(source_mode="per_chat_files", input_dir=str(self.root), input_glob="*/same.json")
        rows, _ = self.build([], **options)
        self.assertEqual({"telegram:1", "telegram:2"}, {r["meta"]["dialog_id"] for r in rows})
        self.assertEqual({"1/same.json", "2/same.json"}, {r["meta"]["source_file"] for r in rows})
        paths[1].write_text(json.dumps(dialog([self.q, self.a], None)))
        with self.assertRaisesRegex(ValueError, "chat ID"):
            self.build([], output_dir=str(self.root / "fail"), **options)
        self.assertFalse((self.root / "fail").exists())

    def test_self_quote_of_merged_question_does_not_change_earlier_sample(self):
        events = [self.q, message(2, "details"), answer(3, "first")]
        before, _ = self.build(events)
        after, _ = self.build([*events, message(4, "continue", reply_to=1), answer(5, "second")],
                              output_dir=str(self.root / "again"))
        self.assertEqual(before[0]["messages"], after[0]["messages"])
        self.assertEqual([1, 2, 3, 4], after[1]["meta"]["context_message_ids"])

    def test_builder_temporal_sft_acceptance(self):
        from sft_quality import check_records

        messages = []
        for i in range(100):
            messages.extend([message(i * 2 + 1, f"Question {i}", minute=i * 200),
                             answer(i * 2 + 2, "Да", minute=i * 200 + 1)])
        rows, _ = self.build(messages)
        train, val, test, stats = temporal_probe.split_partitions(rows)
        self.assertEqual([90, 5, 5], list(map(len, (train, val, test))))
        self.assertEqual(0, stats["excluded_target_ids"])
        check_records(train, val, self.cfg, split_mode=stats["split_mode"])
        with self.assertRaises(ValueError):
            check_records(train, val, self.cfg, split_mode="chat")
        with self.assertRaises(ValueError):
            check_records(rows, val, self.cfg, split_mode="temporal")

    def test_canonical_ids_dedup_and_exclusions(self):
        rows, stats = self.build(chats=[
            dialog([self.q, self.a], " +002 "), dialog([dict(self.q, id="01 "), dict(self.a, id=" 2")]),
            dialog([message(1, "Other"), self.a], " 07 "),
        ], exclude_chat_ids=[7])
        self.assertEqual(1, len(rows))
        self.assertEqual(2, stats["raw_duplicates_removed"])
        self.assertEqual(1, stats["dialog_skip_reasons"]["excluded_chat_id"])
        self.assertEqual(2, rows[0]["meta"]["chat_id"])
        self.assertEqual("telegram:2", rows[0]["meta"]["dialog_id"])

    def test_short_retention_after_dedup_and_anonymous_leakage(self):
        rows, stats = self.build([self.q, answer(2, "Да"), message(3, "", photo="x"),
                                  message(4, self.q["text"]), answer(5, "Да")])
        self.assertEqual(1, stats["short_assistant_kept"])
        self.assertEqual(1, stats["short_assistant_deduplicated"])
        other = deepcopy(rows[0])
        other["meta"].update(chat_id=9, dialog_id="other", participant="Alias")
        other["messages"][1]["content"] = other["messages"][1]["content"].replace("Peer", "Alias")
        with self.assertRaisesRegex(ValueError, "Anonymous"):
            builder.verify_split(rows, [other], self.cfg, stats)

    def test_validation_contract(self):
        rows, _ = self.build([self.q, self.a])
        row = rows[0]
        for marker in ("<s>", "</s>", "<|eot_id|>", "<media>", "<MEDIA>", "\ufffd"):
            for j in range(3):
                bad = deepcopy(row)
                bad["messages"][j]["content"] += marker
                self.assertTrue(builder.validate_records([bad], self.cfg))
        for index in (1, 2):
            bad = deepcopy(row)
            bad["messages"][index]["role"] = "user" if index == 2 else "assistant"
            self.assertTrue(builder.validate_records([bad], self.cfg))
        bad = deepcopy(row)
        bad["messages"][1]["content"] = "Plain text"
        self.assertTrue(builder.validate_records([bad], self.cfg))
        self.assertTrue(builder.validate_records([dict(row, meta={})], self.cfg))

    def test_fail_closed_before_output(self):
        self.source_data([dialog([self.q, self.a])])
        for name, result in (("validate_records", ["invalid"]), ("split_train_val", None)):
            fn = (lambda *args: result) if result else (lambda records, cfg: (records, records))
            with patch.object(builder, name, fn), self.assertRaises(ValueError):
                builder.build_dataset(self.cfg)
            self.assertFalse(Path(self.cfg["output_dir"]).exists())
        self.source_data([dialog([self.q, answer(2, "<media>")])])
        with self.assertRaises(ValueError):
            builder.build_dataset(self.cfg)
        self.assertFalse(Path(self.cfg["output_dir"]).exists())

    def test_legacy_split_isolation_and_repeat_gate(self):
        self.cfg["split"]["val_ratio"] = 0.5
        chats = [dialog([message(1, f"Chat {i}"), self.a], i) for i in range(2, 24)]
        rows, stats = self.build(chats=chats)
        self.assertEqual(len(chats), len(rows))
        self.assertEqual(0, stats["split_chat_overlap"])
        self.assertEqual(0, stats["split_example_overlap"])
        train, val = builder.split_train_val(rows, self.cfg)
        self.assertTrue(train and val)
        for row in rows:
            key = row["meta"]["dialog_id"]
            bucket = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            self.assertEqual(bucket < 0.5, row in val)
        other = deepcopy(rows[0])
        other["messages"][-1]["content"] = "Different answer"
        with self.assertRaisesRegex(ValueError, "Repeated source target"):
            builder.verify_split([rows[0], other], [], self.cfg, stats)
        self.cfg["split"]["by_dialog"] = False
        with self.assertRaises(ValueError):
            builder.split_train_val(rows, self.cfg)


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = []
        for i in range(100):
            dt = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i * 3)
            end = (dt + timedelta(minutes=1)).isoformat()
            self.rows.append(dict(
                meta=dict(chat_id=" 007 " if i % 2 else 7, dialog_id=f"file:{i}", block_id=f"block:{i}",
                          context_message_ids=[i], target_message_ids=[i + 100],
                          time_start=dt.isoformat(), target_time_start=end, time_end=end,
                          context_available_at=dt.isoformat(), target_available_at=end,
                          short_target=True, all_short_enabled=True),
                messages=[dict(role="system", content="S"),
                          dict(role="user", content=f"Собеседник: A\nСообщение: Q {i}\nОтветь:"),
                          dict(role="assistant", content="Да")],
            ))

    def write(self, name, rows):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        builder.write_jsonl(path, rows)
        return path

    def test_strict_split_boundaries_versions_and_cross_role_collisions(self):
        rows = self.rows
        rows[0]["meta"]["target_available_at"] = rows[90]["meta"]["time_start"]
        rows[90]["meta"]["target_available_at"] = rows[95]["meta"]["time_start"]
        rows[91]["meta"]["context_message_ids"] = [" 0101 "]
        rows[92]["meta"]["block_id"] = rows[89]["meta"]["block_id"]
        rows[95]["meta"]["context_message_ids"] = [193]
        rows[96]["messages"][1]["content"] = rows[93]["messages"][1]["content"].replace(": A", ": B")
        rows[97]["meta"]["target_message_ids"] = [" 02 "]
        train, val, test, stats = temporal_probe.split_partitions(reversed(rows))
        self.assertEqual((88, 2, 2), (len(train), len(val), len(test)))
        self.assertEqual(2, stats["edit_boundary_drop"])
        self.assertEqual(2, stats["block_boundary_drop"])
        self.assertEqual(3, stats["boundary_drop"])
        self.assertEqual(1, stats["duplicate_drop"])
        self.assertEqual(8, stats["excluded_target_ids"])
        for left, right in ((train, val), (train, test), (val, test)):
            self.assertLess(max(temporal_probe.stamp(r, "target_available_at") for r in left),
                            min(temporal_probe.stamp(r, "time_start") for r in right))
            self.assertFalse(set().union(*(temporal_probe.ids(r) for r in left))
                             & set().union(*(temporal_probe.ids(r) for r in right)))
        self.assertEqual(("7", "Q 93"), temporal_probe.query(val[0]))

    def test_temporal_cli_and_embargo(self):
        source = self.write("train.jsonl", self.rows)
        dest = self.root / "parts"
        script = SCRIPT.with_name("temporal_probe.py")
        command = [sys.executable, "-B", str(script), str(source), str(dest), "--gap-seconds", "10800"]
        proc = subprocess.run(command, cwd=self.root, capture_output=True, timeout=20)
        self.assertEqual(0, proc.returncode, proc.stderr)
        self.assertEqual({"train.jsonl", "val.jsonl", "test.jsonl", "counts.json"}, {p.name for p in dest.iterdir()})
        counts = json.loads((dest / "counts.json").read_text())
        self.assertEqual(counts, json.loads(proc.stdout))
        self.assertEqual("temporal", counts["split_mode"])
        self.assertEqual(1, counts["gap_drop"])
        self.assertEqual([90, 4, 5], [len(jsonl(dest / (part + ".jsonl"))) for part in ("train", "val", "test")])
        self.assertEqual(4, counts["val_short"])

    def test_missing_ambiguous_or_inverted_provenance_rejected(self):
        for change in (dict(chat_id=False), dict(chat_id=" "), dict(context_message_ids=[True]),
                       dict(target_message_ids=[" 101 "]), dict(context_message_ids=[" 0100 "]),
                       dict(target_time_start=None), dict(context_available_at="2029-01-01T10:00:00Z"),
                       dict(target_available_at="2025-01-01T10:00:00Z"), dict(all_short_enabled=False),
                       dict(all_short_enabled=None), dict(dialog_id=""),
                       dict(time_start="2026-01-01T00:00:00")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                temporal_probe.split_partitions([dict(self.rows[0], meta={**self.rows[0]["meta"], **change}),
                                                 *self.rows[1:]])

    def test_legacy_probe_keeps_diagnostic_contract(self):
        for row in self.rows:
            for key in ("context_available_at", "target_time_start", "target_available_at"):
                del row["meta"][key]
        train, late, counts = temporal_probe.split(self.rows)
        self.assertEqual((90, 10, 100), (len(train), len(late), counts["unverified_versions"]))
        with self.assertRaises(ValueError):
            temporal_probe.split_partitions(self.rows)

    def test_comparison_source_coverage_and_name_blind_pairs(self):
        alias = deepcopy(self.rows[0])
        alias["meta"].update(dialog_id="other", chat_id=" 07 ", context_message_ids=[" 0100 "],
                             target_message_ids=[401])
        alias["messages"][1]["content"] = alias["messages"][1]["content"].replace(": A", ": B")
        self.write("old/train.jsonl", self.rows[:2])
        self.write("old/val.jsonl", [])
        self.write("new/train.jsonl", self.rows[:1])
        self.write("new/val.jsonl", [alias])
        report = compare_splits.compare(self.root / "old", self.root / "new")
        overlap = report["new_train_overlap_new_val"]
        self.assertEqual(1, overlap["chats"])
        self.assertEqual(1, overlap["messages"])
        self.assertEqual(0, overlap["last_pairs"])
        self.assertEqual(1, overlap["anonymous_last_pairs"])
        self.assertEqual(1, report["train_target_coverage"]["lost"])
        self.assertNotIn("Собеседник", str(report))

    def test_post_trim_comparison_with_synthetic_tokenizer(self):
        class FakeTokenizer:
            bos_token_id, eos_token_id = 1, 2

            def apply_chat_template(self, messages, **kwargs):
                return "".join(m["content"] for m in messages)

            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=list(map(ord, text)) + ([2] if text.endswith("Да") else []))

        short = self.rows[0]
        long = deepcopy(short)
        long["messages"][1:1] = self.rows[1]["messages"][1:]
        long["meta"].update(context_message_ids=[501, 502, 503], target_message_ids=[504])
        rejected = deepcopy(self.rows[2])
        rejected["messages"][-1]["content"] = "Long " * 50 + "Да"
        rejected["meta"]["target_message_ids"] = [505, 506]
        limit = sum(len(m["content"]) for m in short["messages"]) + 1
        counts, groups = compare_splits.measure(self.write("pairs.jsonl", [short, long, rejected]),
                                                tok=FakeTokenizer(), cfg=dict(max_seq_len=limit))
        self.assertEqual(1, counts["trimmed_history"])
        self.assertEqual(2, counts["accepted_target_ids"])
        self.assertEqual(2, counts["excluded_target_ids"])
        self.assertEqual(3, len(groups["examples"]))
        self.assertEqual(1, len(groups["token_examples"]))
        self.assertEqual(1, len(groups["token_prompts"]))


if __name__ == "__main__":
    unittest.main()
