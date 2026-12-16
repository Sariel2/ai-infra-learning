"""K14 checks. No GPU, package installation, public model, or external data."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import finetune as lesson


class Tokenizer:
    eos_token_id = 99
    pad_token_id = 99  # Exercise a shared ID for EOS and padding.

    def encode(self, text, add_special_tokens):
        return [{"A": 20, "B": 21}[text]]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        prefix = [10, 11, 12, 13]
        if add_generation_prompt:
            return prefix
        return prefix + self.encode(messages[-1]["content"], False) + [99, 7]


class TrainingTests(unittest.TestCase):
    def test_default_cli(self):
        result = subprocess.run([sys.executable, "-BS", lesson.__file__], capture_output=True,
                                text=True, check=True)
        for text in ["64 8 8", "targets=2 loss=0.458145 prompt_included=0.214034",
                     "step=1 loss=0.533451 a0=1.000000 b=0.549834 valid=8/8",
                     "step=8 loss=0.041174 a0=1.663720 b=2.025147 valid=8/8",
                     "540672", "cards=8 micro=2 accumulation=4 global=64"]:
            self.assertIn(text, result.stdout)

    def test_mask(self):
        ids, attn, labels = lesson.collate([10, 11, 12, 13], [20, 99], 0, 7)
        self.assertEqual(ids, [10, 11, 12, 13, 20, 99, 0])
        self.assertEqual(attn, [1] * 6 + [0])
        self.assertEqual(labels, [-100] * 4 + [20, 99, -100])
        self.assertEqual([(i, y) for i, y in enumerate(labels[1:]) if y != -100],
                         [(3, 20), (4, 99)])

    def test_encode(self):
        prompt, target, (ids, attn, labels) = lesson.encode(Tokenizer(), "发票", "B")
        self.assertEqual(prompt, [10, 11, 12, 13])
        self.assertEqual(target, [21, 99])
        self.assertEqual(ids[5:7], [99, 99])
        self.assertEqual(attn[5:7], [1, 0])
        self.assertEqual(labels[5:7], [99, -100])
        self.assertEqual(len(ids), 128)

    def test_bad_template(self):
        tok = Tokenizer()
        with patch.object(tok, "apply_chat_template", side_effect=([1], [2, 20, 99])):
            with self.assertRaises(ValueError):
                lesson.encode(tok, "快递", "A")
        with patch.object(tok, "encode", return_value=[20, 21]):
            with self.assertRaises(ValueError):
                lesson.encode(tok, "快递", "A")

    def test_empty_or_truncated(self):
        for prefix, answer, width in [([], [4], 3), ([1], [], 4), ([1, 2], [20, 99], 3)]:
            with self.assertRaises(ValueError):
                lesson.collate(prefix, answer, 0, width)

    def test_independent_groups(self):
        data = lesson.dataset()
        self.assertEqual([len(data[k]) for k in ("train", "valid", "test")], [64, 8, 8])
        keys, texts = set(), set()
        for part in data.values():
            groups = {k for k, _, _ in part}
            self.assertTrue(keys.isdisjoint(groups))
            keys.update(groups)
            self.assertEqual(sum(y == "A" for _, _, y in part), len(part) // 2)
            for _, text, y in part:
                self.assertNotIn(text, texts)
                texts.add(text)
                self.assertEqual(lesson.features(text), (1, 0) if y == "A" else (0, 1))
        self.assertEqual(len(keys), 24)

    def test_low_rank_gradient(self):
        # Use asymmetric synthetic features and a nonzero B to catch swapped axes/signs.
        rows = [("a", "快递", "A"), ("b", "发票", "B"), ("c", "快递发票", "B")]
        p = [.3, -.8, -.65]
        _, _, da, db = lesson.objective(rows, p[:2], p[2])
        eps = 1e-5
        for k, analytic in enumerate(da + [db]):
            plus, minus = p.copy(), p.copy()
            plus[k] += eps
            minus[k] -= eps
            hi = lesson.objective(rows, plus[:2], plus[2])[0]
            lo = lesson.objective(rows, minus[:2], minus[2])[0]
            self.assertAlmostEqual(analytic, (hi - lo) / (2 * eps), places=8)

    def test_zero_initialization(self):
        rows = lesson.dataset()["train"]
        loss, hits, da, db = lesson.objective(rows, [1., -1.], 0.)
        self.assertAlmostEqual(loss, math.log1p(math.exp(.2)))
        self.assertEqual((hits, da), (0, [0., 0.]))
        self.assertAlmostEqual(db, -1 / (1 + math.exp(-.2)))
        self.assertEqual(lesson.objective(rows, [0., 0.], 0.)[2:], ([0., 0.], 0.))

    def test_same_global_batch(self):
        for cards in (1, 2, 4, 8):
            samples = []
            for rank in range(cards):
                batches = lesson.microbatches(cards, rank)
                self.assertEqual(len(batches), 32 // cards)
                for batch in batches:
                    self.assertEqual(len(batch), 2)
                    samples.extend(batch)
            self.assertEqual(sorted(samples), list(range(64)))
        for cards, rank in [(3, 0), (0, 0), (8, 8), (4, -1)]:
            with self.assertRaises(ValueError):
                lesson.microbatches(cards, rank)

    def test_greedy_evaluation_uses_generated_prefix(self):
        # A wrong first token must be fed back to the second step, not the gold label.
        backend = MagicMock()
        model = MagicMock()
        logits = model.return_value.logits.__getitem__.return_value
        logits.argmax.return_value.item.side_effect = [20, 99, 21, 7, 21, 99]
        cases = [([1], [20, 99], None), ([2], [21, 99], None), ([3], [20, 99], None)]
        result = lesson.evaluate(backend, model, cases, "unused")
        self.assertEqual(result["first"], 2)
        self.assertEqual(result["exact"], 1)
        self.assertEqual(result["ids"], [[20, 99], [21, 7], [21, 99]])
        self.assertEqual([x.args[0][0] for x in backend.tensor.call_args_list],
                         [[1], [1, 20], [2], [2, 21], [3], [3, 21]])

    def test_model_checksum(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            hashes = {"model.safetensors": hashlib.sha256(b"X").hexdigest(),
                      "config.json": hashlib.sha1(b"blob 1\0X").hexdigest()}
            with patch.object(lesson, "FILES", hashes):
                with self.assertRaises(ValueError):
                    lesson.verify_snapshot(root)
                for name in hashes:
                    (root / name).write_bytes(b"X")
                lesson.verify_snapshot(root)
                (root / "config.json").write_bytes(b"Y")
                with self.assertRaises(ValueError):
                    lesson.verify_snapshot(root)

    def test_adapter_load_guard(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            record = dict(revision=lesson.REVISION, hashes={})
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (root / name).write_bytes(b"X")
                record["hashes"][name] = hashlib.sha256(b"X").hexdigest()
            (root / "metrics.json").write_text(json.dumps(record))
            self.assertEqual(lesson.adapter_checks(root), record)
            (root / "adapter_config.json").write_bytes(b"Y")
            with self.assertRaises(ValueError):
                lesson.adapter_checks(root)
            record["revision"] = "other"
            (root / "metrics.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "权重修订"):
                lesson.adapter_checks(root)

    def test_never_launch_implicitly(self):
        for opts in [["--gpu", "A100"], ["--live"], ["--live", "--cards", "3"],
                     ["--live", "--cards", "2", "--gpu", "H200", "--model", ".", "--test-adapter", "."],
                     ["--live", "--cards", "1", "--gpu", "H200", "--model", ".", "--out", "."]]:
            proc = subprocess.run([sys.executable, "-BS", lesson.__file__] + opts, capture_output=True,
                                  text=True)
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn("import torch", proc.stderr)


if __name__ == "__main__":
    unittest.main()
