"""Learning-free checks for the clip-level teacher contract."""

import os
import sys
import unittest

import torch
import torchaudio.functional as AF

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for path in (os.path.join(ROOT, "model"), os.path.join(ROOT, "vild"),
             os.path.join(ROOT, "utils"), os.path.join(ROOT, "shared_vild")):
    if path not in sys.path:
        sys.path.insert(0, path)

from teacher_train import LabeledAudioDataset, _clip_log_probs, _spec_augment


class _Config:
    max_segments = 5

    @staticmethod
    def get_classes_for_text_prompts():
        return ["target", "others"]


class _BadParser:
    @staticmethod
    def load_and_segment(_path):
        return []


class TeacherContractTest(unittest.TestCase):
    def test_clip_probability_is_mean_segment_probability(self):
        logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0], [0.5, 0.1], [1.0, 0.0], [0.0, 1.0]])
        got = _clip_log_probs(logits, 1, 5).exp()
        expected = torch.softmax(logits, dim=-1).mean(0, keepdim=True)
        self.assertTrue(torch.allclose(got, expected, atol=1e-7))

    def test_delta_channels_are_recomputed_from_masked_base(self):
        mel = torch.cat([torch.full((1, 1, 64, 101), -40.0), torch.zeros(1, 2, 64, 101)], dim=1)
        torch.manual_seed(1)
        out = _spec_augment(mel, 12, 20)
        self.assertTrue(torch.allclose(out[:, 1:2], AF.compute_deltas(out[:, :1])))
        self.assertTrue(torch.allclose(out[:, 2:3], AF.compute_deltas(AF.compute_deltas(out[:, :1]))))
        self.assertTrue(torch.isfinite(out).all())

    def test_parse_failure_is_fatal(self):
        with self.assertRaises(RuntimeError):
            LabeledAudioDataset([("missing.wav", "target")], _BadParser(), _Config())


if __name__ == "__main__":
    unittest.main()

