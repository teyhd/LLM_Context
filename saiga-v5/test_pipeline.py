import contextlib
import io
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pipeline
import recipe
import sft_quality as q


class PipelineTests(unittest.TestCase):
    def test_demo(self):
        self.assertEqual(pipeline.demo(), dict(mode="synthetic", accepted=[90, 5, 5],
                                               planned_updates=12, optimizer_steps=0))

    def test_prompt_contract(self):
        custom = dict(system_prompt="Отвечай одним предложением.",
                      user_instruction_template="Собеседник: {who}\nТекст: {text}\nКороткий ответ:")
        with tempfile.TemporaryDirectory() as tmp:
            path, receipt = Path(tmp) / "prompt.json", Path(tmp) / "review.json"
            q.write_json(path, custom)
            prompt = pipeline.prompt_settings(path)
            train, val, test, stats = pipeline.synthetic_parts(prompt)
            args = ((train, val, test), pipeline.FixtureTokenizer(),
                    recipe.profile(recipe.RATES[0]), stats["gap_seconds"])
            summary, _, _ = pipeline.audit(*args, prompt)
            self.assertEqual(summary["inputs"]["prompt"], dict(custom, use_user_name_template=True))
            self.assertEqual(summary["train"]["accepted"], 90)
            q.write_json(receipt, summary)
            with self.assertRaises(ValueError):
                pipeline.audit(*args, pipeline.prompt_settings())
            q.write_json(path, dict(custom, system_prompt="Ответь коротко."))
            argv = ["pipeline.py", "--data", tmp, "--prompt-config", str(path),
                    "--approved-audit", str(receipt), "--train", str(Path(tmp) / "run")]
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "approved prompt differs"):
                pipeline.main()
            self.assertFalse((Path(tmp) / "run").exists())

    def test_recipe_contrast(self):
        first, second = map(recipe.profile, recipe.RATES)
        self.assertEqual({k for k in first if first[k] != second[k]}, {"learning_rate", "run_name"})
        self.assertEqual(len(set(first["lora_target_modules"])), 7)
        self.assertEqual(q.warmup(first, 63768), (7972, 398))
        with self.assertRaises(ValueError):
            recipe.profile(0.01)

    def test_weighting(self):
        scores = q.eval_metrics([(1, 1, "x"), (3, 1, "x"), (4, 8, "y")])
        self.assertAlmostEqual(scores["eval_token_nll"], 3.6)
        self.assertAlmostEqual(scores["eval_chat_nll"], 3.0)

    def test_training_requires_review(self):
        for args in (["--train", "run"], ["--data", "data", "--train", "run"],
                     ["--approved-audit", "review.json"]):
            with patch.object(sys, "argv", ["pipeline.py", *args]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    pipeline.main()
                self.assertEqual(exc.exception.code, 2)

    def test_whole_turn_trimming(self):
        tok = pipeline.FixtureTokenizer()
        user = dict(role="user", content="Q")
        old = dict(role="assistant", content="A")
        counts = Counter()
        cfg = {"max_seq_len": 32, "max_answer_tokens": 2}
        sample = q.encode_sample(tok, [user, old, user], "ok", cfg, counts)
        self.assertEqual(counts["removed_pairs"], 1)
        self.assertEqual(sample["labels"][-3:], [ord("o"), ord("k"), tok.eos_token_id])
        self.assertIsNone(q.encode_sample(tok, [user], "long", cfg, counts))
        self.assertEqual(counts["answer_too_long"], 1)
