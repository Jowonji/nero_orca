"""D1-MULTIVIEW-SERVER-02 P2: deploy_check failure paths (full SHA, code file hashes, contract class)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lerobot_integration import deploy_check as dc
from lerobot_integration.contract import CAMERAS, JOINT_NAMES, TIMING_KEY, TIMING_NAMES, require_usable

SHA = "0123456789abcdef0123456789abcdef01234567"


def _vec():
    return {"dtype": "float32", "shape": [24], "names": list(JOINT_NAMES)}


def _dataset(root: Path, kind: str, timing_names=TIMING_NAMES, save_failed=False, status="complete",
             timing_shape=None) -> Path:
    feats = {"observation.state": _vec(), "action": _vec()}
    if kind == "legacy":
        feats["observation.images.data"] = {"dtype": "video", "shape": [480, 640, 3]}
    else:
        for c in CAMERAS:
            feats[c.dataset_key] = {"dtype": "video", "shape": list(c.shape)}
        feats[TIMING_KEY] = {"dtype": "float64", "shape": timing_shape or [len(timing_names)],
                             "names": list(timing_names)}
        side = root / "meta" / "d1_multiview"
        side.mkdir(parents=True)
        rec = {"status": status, "accepted_episodes": 1, "cameras": {c.key: {"provenance": "fake"} for c in CAMERAS}}
        if save_failed:
            rec["save_failed"] = {"error": "OSError: disk full"}
        (side / "recording.json").write_text(json.dumps(rec))
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps(
        {"fps": 15, "total_episodes": 1, "total_frames": 10, "features": feats}))
    return root


class DeployCheckTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        t = Path(self._tmp.name)
        self.code = t / "code"
        (self.code / "lerobot_integration").mkdir(parents=True)
        (self.code / "lerobot_integration" / "a.py").write_text("x = 1\n")
        (self.code / "CODE_SHA").write_text(SHA + "\n")
        self.data = t / "data"
        _dataset(self.data / "d1", "d1")
        _dataset(self.data / "oct", "legacy")
        self.man = dc.make(SHA, self.code, [self.data / "d1", self.data / "oct"])

    def tearDown(self):
        self._tmp.cleanup()

    def test_clean_deploy_passes_and_classes_are_distinct(self):
        rep = dc.check(self.man, self.data, self.code)
        self.assertEqual(rep["status"], "pass", rep["problems"])
        self.assertEqual(rep["datasets"]["d1"]["contract"], "d1_multiview_timing")
        self.assertEqual(rep["datasets"]["oct"]["contract"], "legacy_one_view")

    def test_short_sha_refused_and_sha_must_match_fully(self):
        with self.assertRaises(SystemExit):
            dc.make(SHA[:12], self.code, [self.data / "d1"])
        (self.code / "CODE_SHA").write_text(SHA[:12])  # a prefix is not a match
        self.assertIn("code SHA", " ".join(dc.check(self.man, self.data, self.code)["problems"]))

    def test_changed_or_extra_code_file_fails(self):
        (self.code / "lerobot_integration" / "a.py").write_text("x = 2\n")
        (self.code / "lerobot_integration" / "b.py").write_text("")
        rep = dc.check(self.man, self.data, self.code)
        self.assertEqual(rep["code_files"]["changed"], ["lerobot_integration/a.py"])
        self.assertEqual(rep["code_files"]["extra"], ["lerobot_integration/b.py"])
        self.assertEqual(rep["status"], "fail")

    def test_bad_timing_contract_or_save_failed_is_a_problem(self):
        bad = _dataset(Path(self._tmp.name) / "bad", "d1", timing_names=TIMING_NAMES[:-1])
        self.assertTrue(any(TIMING_KEY in p for p in dc.schema(bad)["problems"]))
        failed = _dataset(Path(self._tmp.name) / "failed", "d1", save_failed=True)
        self.assertTrue(any("save_failed" in p for p in dc.schema(failed)["problems"]))
        wrong_shape = _dataset(Path(self._tmp.name) / "shape", "d1", timing_shape=[len(TIMING_NAMES), 1])
        self.assertTrue(any("shape" in p for p in dc.schema(wrong_shape)["problems"]))

    def test_unfinalized_recording_cannot_be_bundled_or_deployed(self):
        for status in ("recording", "finalize_failed"):
            ds = _dataset(Path(self._tmp.name) / status, "d1", status=status)
            self.assertTrue(any("not finalized" in p for p in dc.schema(ds)["problems"]))
            with self.assertRaises(SystemExit):  # make (make_bundle.sh) writes no manifest
                with mock.patch("sys.argv", ["dc", "make", "--code-sha", SHA, "--code-root", str(self.code),
                                             "--dataset", str(ds), "--out", str(ds.parent / "m.json")]):
                    dc.main()
            self.assertFalse((ds.parent / "m.json").exists())
        # failure history is refused even if the status claims "complete"
        hist = _dataset(Path(self._tmp.name) / "hist", "d1")
        rp = hist / "meta" / "d1_multiview" / "recording.json"
        rp.write_text(json.dumps({**json.loads(rp.read_text()), "finalize_failed": {"error": "OSError"}}))
        self.assertRaisesRegex(ValueError, "finalize_failed", require_usable, hist)
        hist2 = _dataset(Path(self._tmp.name) / "hist2", "d1")
        (hist2 / "meta" / "d1_multiview" / "attempts.jsonl").write_text(
            json.dumps({"attempt": 0, "accepted": False, "save_error": "OSError: disk full"}) + "\n")
        self.assertRaisesRegex(ValueError, "save_episode failed", require_usable, hist2)
        # finalized on the dev PC, then left unfinished on the server copy: check fails
        rec = self.data / "d1" / "meta" / "d1_multiview" / "recording.json"
        rec.write_text(rec.read_text().replace('"complete"', '"recording"'))
        self.assertEqual(dc.check(self.man, self.data, self.code)["status"], "fail")


if __name__ == "__main__":
    unittest.main()
