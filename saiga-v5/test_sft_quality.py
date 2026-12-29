"""CPU contract tests. No model initialization, optimization, or network."""

import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import sft_quality as q

TEMPLATE = "Собеседник: {who}\nСообщение: {text}\nОтветь:"
SYSTEM = {"role": "system", "content": "Отвечай кратко и по существу."}
USER = {"role": "user", "content": TEMPLATE.format(who="Тест", text="Привет!")}
HISTORY = [SYSTEM, USER]
ROW = {"messages": [*HISTORY, {"role": "assistant", "content": "Привет!"}], "meta": {"dialog_id": "a"}}
CFG = {"max_answer_tokens": 512, "max_seq_len": 2048}


class Guards(unittest.TestCase):
    def test_loss(self):
        for v in (None, float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                q.selection(1, v)
        for loss in (1, 1.2):
            self.assertFalse(q.selection(1, loss)["candidate"])
        self.assertEqual(q.selection(1, 0.99)["status"], "pending_blind_review")

    def test_schedule(self):
        cfg = dict(max_steps=3000, effective_warmup_steps=30, warmup_ratio=0.00366)
        self.assertEqual(q.warmup(cfg, 10), (3000, 30))
        cfg.pop("effective_warmup_steps")
        cfg["warmup_ratio"] = 0.05
        self.assertEqual(q.warmup(cfg, 10), (3000, 150))
        with self.assertRaises(ValueError):
            q.warmup(dict(cfg, warmup_steps=3000), 1)

    def test_splits(self):
        prompt = {"system_prompt": "Отвечай кратко и по существу.", "user_instruction_template": TEMPLATE}
        for val in ([], [ROW], [dict(ROW, meta={"dialog_id": "b"})]):
            with self.assertRaises(ValueError):
                q.check_records([ROW], val, prompt)
        for item in ({"role": "user", "content": "a"}, {"role": "assistant", "content": "<MEDIA>"}):
            with self.assertRaises(ValueError):
                q.validate_row([*HISTORY, item])
        with self.assertRaises(ValueError):
            q.validate_row([SYSTEM, USER, USER, USER, ROW["messages"][-1]])

    def test_contract(self):
        audit = {
            "mode": "audit",
            "legacy_eval_only": False,
            "inputs": {"x": "ok"},
            "train_rows": 2,
            "val_rows": 1,
            "train": {"accepted": 1, "answer_too_long": 1},
            "val": {"accepted": 1},
        }
        q.verify_audit(audit, {"x": "ok"}, 2, 1)
        for invalid in [
            dict(audit, mode="check"),
            dict(audit, inputs={}),
            dict(audit, train={"accepted": 1}),
        ]:
            with self.assertRaises(ValueError):
                q.verify_audit(invalid, {"x": "ok"}, 2, 1)

    def test_resume_no_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            p = run / "checkpoint-500"
            p.mkdir()
            q.write_json(run / "input_contract.json", {"a": 1})
            q.write_json(run / "baseline.json", {"eval_loss": 3.0})
            for name in q.STATE:
                (p / name).write_bytes(b"untouched")
            q.write_json(p / "trainer_state.json", dict(global_step=500, max_steps=1000))
            q.seal_checkpoint(p)
            archived = run / "adapter-archive" / p.name
            self.assertEqual((archived / q.STATE[1]).read_bytes(), b"untouched")
            self.assertFalse((archived / "optimizer.pt").exists())
            self.assertEqual(q.verify_resume(p, run, {"a": 1}), str(p.resolve()))
            q.write_json(run / "input_contract.json", {"a": 2})
            with self.assertRaises(ValueError):
                q.verify_resume(p, run, {"a": 2})
            q.write_json(run / "input_contract.json", {"a": 1})
            (run / "baseline.json").unlink()
            with self.assertRaises(ValueError):
                q.verify_resume(p, run, {"a": 1})
            q.write_json(run / "baseline.json", {"eval_loss": 3.0})
            with self.assertRaises(ValueError):
                q.verify_resume(p, run, {})
            (p / "rng_state.pth").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                q.verify_resume(p, run, {"a": 1})
            self.assertEqual((p / "optimizer.pt").read_bytes(), b"untouched")
            self.assertEqual((p / "scheduler.pt").read_bytes(), b"untouched")
            (p / "adapter").mkdir()
            (p / "adapter" / "adapter_config.json").write_text("{}")
            with self.assertRaises(ValueError):
                q.checkpoint_digest(p)


@unittest.skipUnless(os.getenv("SFT_TEST_TOKENIZER"), "set SFT_TEST_TOKENIZER to the local Saiga snapshot")
class TokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained(os.environ["SFT_TEST_TOKENIZER"], local_files_only=True)

    def test_labels(self):
        t = self.tok
        prompt = t.apply_chat_template(
            HISTORY, add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        for a in [
            "Привет!",
            "Хорошо\nА ты как?",
            "Ну...",
            ":-)",
            "19:00",
            "Ага",
            ")))",
            "Да, конечно.",
            "Окей",
            "!",
            "...",
            "Ха-ха",
        ]:
            s = q.encode_sample(t, HISTORY, a, CFG, Counter())
            native = t.apply_chat_template(
                HISTORY + [dict(role="assistant", content=a)],
                tokenize=True,
                add_generation_prompt=False,
                return_dict=True,
            ).input_ids
            self.assertEqual(s["input_ids"], native)
            self.assertEqual(s["labels"], [-100] * len(prompt) + native[len(prompt) :])
            self.assertEqual(t.decode(s["labels"][len(prompt) : -1]), a)
            self.assertEqual(s["labels"][-1], t.eos_token_id)

    def test_long_turns(self):
        t = self.tok
        stats = Counter()
        self.assertIsNone(q.encode_sample(t, HISTORY, "слово " * 700, CFG, stats))
        self.assertEqual(stats["answer_too_long"], 1)
        data = [SYSTEM] + [USER, {"role": "assistant", "content": "Вот и хорошо. " * 60}] * 20 + [USER]
        r = q.encode_sample(t, data, "Ладно", CFG, stats)
        self.assertEqual(stats["trimmed_history"], 1)
        self.assertGreater(stats["removed_pairs"], 0)
        self.assertLessEqual(len(r["input_ids"]), 2048)
        text = t.decode(r["input_ids"])
        self.assertEqual(text.count(t.bos_token), 1)
        self.assertIn(SYSTEM["content"], text)
        self.assertIn(USER["content"], text)
        self.assertIsNone(
            q.encode_sample(t, [SYSTEM, dict(USER, content="Текст " * 3000)], "Ответ", CFG, stats)
        )
