"""D1-MULTIVIEW-SERVER-02 P1: two-view recorder on fake devices behind the real safety path.

Episodes with a missing, stale, skewed or reused frame, or an abort, must not reach the LeRobot
dataset; the clean ones must load and replay equal to the step log. No camera, port or network.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from lerobot_integration import offline_infer, smoke_act, smoke_vla
from lerobot_integration.contract import GLOBAL_RGB, LOCAL_RGB, require_usable
from lerobot_integration.multiview import (
    SIDECAR,
    CameraFrame,
    EpisodeAbort,
    RecordingFailed,
    FakeActionSource,
    MultiViewRecorder,
    RecorderConfig,
    fake_rig,
    inject_fault,
    replay_rig,
    verify,
)

FRAMES = 8
# The loop period is not under test here (fake faults are stamp faults); a loaded CI box must not flake.
LOOSE = dict(fps=15, max_period_error_s=1.0)


class RecorderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ds"

    def tearDown(self):
        self._tmp.cleanup()

    def test_bad_episodes_excluded_clean_ones_replay(self):
        m = FRAMES // 2
        robot, sources, _ = fake_rig("fake_request")
        rec = MultiViewRecorder(self.root, robot, sources, RecorderConfig(**LOOSE))
        src = FakeActionSource()

        def abort_mid(obs, step):
            if step == m:
                raise EpisodeAbort("operator abort")
            return src(obs, step)

        results = [rec.record_episode(FRAMES, "t", src)]
        for key, kind in [(LOCAL_RGB, "drop"), (GLOBAL_RGB, "reuse"), (LOCAL_RGB, "stale"), (GLOBAL_RGB, "skew")]:
            inject_fault(sources, key, kind, m)
            results.append(rec.record_episode(FRAMES, "t", src))
        results.append(rec.record_episode(FRAMES, "t", abort_mid))
        results.append(rec.record_episode(FRAMES, "t", src))
        rec.finalize()

        self.assertEqual([r.accepted for r in results], [True, False, False, False, False, False, True])
        self.assertEqual([r.episode_index for r in results], [0, None, None, None, None, None, 1])
        why = [" ".join(r.reasons) for r in results]
        self.assertIn("local_rgb: frame missing", why[1])
        self.assertIn("global_rgb: frame reused", why[2])
        self.assertIn("local_rgb: frame old", why[3])  # robot age gate (0.5 s > 0.2 s)
        self.assertIn("global_rgb: host receive non-finite or outside observation window", why[4])
        for r in results[1:5]:  # stopped at the faulty step, no action sent for it
            self.assertEqual(r.frames, m)
            self.assertIn("bad observation at step", " ".join(r.reasons))
        self.assertIn("aborted: EpisodeAbort", why[5])

        rep = verify(self.root)
        self.assertEqual(rep["status"], "pass", json.dumps(rep, default=str)[:2000])
        self.assertEqual(rep["checks"]["episodes_equal_accepted_attempts"], True)
        self.assertFalse(rep["real_training_eligible"])
        meta = json.loads((self.root / SIDECAR / "recording.json").read_text())
        self.assertEqual(meta["action_label"], "fake_request")
        self.assertEqual({c["provenance"] for c in meta["cameras"].values()}, {"fake"})
        # every attempt, rejected ones included, keeps its step log
        self.assertEqual(len(list((self.root / SIDECAR / "steps").glob("attempt_*.jsonl"))), 7)

    def test_no_send_is_never_recorded_as_delivered(self):
        robot, sources, _ = fake_rig("fake_request")
        with self.assertRaises(ValueError):
            MultiViewRecorder(self.root, robot, sources, RecorderConfig(action_label="delivered", **LOOSE))
        self.assertFalse(self.root.exists())

    def test_delivered_label_is_what_the_device_received(self):
        robot, sources, (nero_dev, orca_dev) = fake_rig("delivered")
        rec = MultiViewRecorder(self.root, robot, sources, RecorderConfig(action_label="delivered", **LOOSE))
        res = rec.record_episode(FRAMES, "t", FakeActionSource())
        rec.finalize()
        self.assertTrue(res.accepted, res.reasons)
        self.assertEqual(len(nero_dev.sent), FRAMES)
        self.assertEqual(len(orca_dev.sent), FRAMES)
        last = json.loads((self.root / SIDECAR / "steps" / "attempt_000000.jsonl").read_text().splitlines()[-1])
        np.testing.assert_allclose(last["dispatch"]["delivered"][:7], np.rad2deg(nero_dev.sent[-1]), atol=1e-9)
        rep = verify(self.root)
        self.assertEqual(rep["status"], "pass")
        self.assertFalse(rep["real_training_eligible"])  # fake cameras and devices


    def test_timestamp_and_sequence_faults_rejected_missing_device_stamp_allowed(self):
        m = FRAMES // 2
        kinds = ["nan_host", "future", "seq_gap", "device_nan"]
        robot, sources, _ = fake_rig("fake_request")
        rec = MultiViewRecorder(self.root, robot, sources, RecorderConfig(**LOOSE))
        src = FakeActionSource()
        clean = rec.record_episode(FRAMES, "t", src)
        bad = []
        for k in kinds:
            inject_fault(sources, GLOBAL_RGB, k, m)
            bad.append(rec.record_episode(FRAMES, "t", src))

        # a source that provides no device stamp at all: allowed, logged as not provided
        inner = sources[LOCAL_RGB].source

        class NoDeviceStamp:
            seq_contract = "contiguous"

            def read_frame(self):
                f = inner.read_frame()
                return CameraFrame(f.image, f.host_receive, None, f.seq)

        sources[LOCAL_RGB].source = NoDeviceStamp()
        no_dev = rec.record_episode(FRAMES, "t", src)
        rec.finalize()

        self.assertTrue(clean.accepted, clean.reasons)
        self.assertTrue(no_dev.accepted, no_dev.reasons)
        why = [" ".join(r.reasons) for r in bad]
        self.assertFalse(any(r.accepted for r in bad))
        self.assertIn("global_rgb: host receive non-finite or outside observation window", why[0])
        self.assertIn("global_rgb: host receive non-finite or outside observation window", why[1])
        self.assertIn("global_rgb: sequence gap frame", why[2])
        self.assertIn("global_rgb: device capture provided but non-finite", why[3])
        step = json.loads((self.root / SIDECAR / "steps" / f"attempt_{no_dev.attempt:06d}.jsonl").read_text().splitlines()[0])
        self.assertFalse(step["cameras"][LOCAL_RGB]["device_capture_provided"])
        self.assertTrue(step["cameras"][GLOBAL_RGB]["device_capture_provided"])
        self.assertEqual(verify(self.root)["status"], "pass")

    def test_bad_observation_stops_dispatch(self):
        m = FRAMES // 2
        robot, sources, (nero_dev, orca_dev) = fake_rig("delivered")
        rec = MultiViewRecorder(self.root, robot, sources, RecorderConfig(action_label="delivered", **LOOSE))
        inject_fault(sources, LOCAL_RGB, "drop", m)
        res = rec.record_episode(FRAMES, "t", FakeActionSource())
        self.assertFalse(res.accepted)
        self.assertEqual((len(nero_dev.sent), len(orca_dev.sent)), (m, m))  # nothing sent from the bad step on

    def test_save_episode_failure_is_kept_and_blocks_the_recording(self):
        robot, sources, _ = fake_rig("fake_request")
        rec = MultiViewRecorder(self.root, robot, sources, RecorderConfig(**LOOSE))
        with mock.patch.object(rec.ds, "save_episode", side_effect=OSError("disk full")):
            with self.assertRaises(RecordingFailed):
                rec.record_episode(FRAMES, "t", FakeActionSource())
        att = json.loads((self.root / SIDECAR / "attempts.jsonl").read_text().splitlines()[0])
        self.assertFalse(att["accepted"])
        self.assertIn("disk full", att["save_error"])
        meta = json.loads((self.root / SIDECAR / "recording.json").read_text())
        self.assertIn("disk full", meta["save_failed"]["error"])
        with self.assertRaises(RecordingFailed):
            rec.record_episode(FRAMES, "t", FakeActionSource())
        with self.assertRaises(RecordingFailed):
            rec.finalize()
        self.assertEqual(meta["status"], "save_failed")
        self.assertEqual(verify(self.root)["status"], "fail")
        self._assert_refused_before_loading(self.root)

    def _assert_refused_before_loading(self, root):
        """Every loading entry point refuses before LeRobotDataset / a policy is constructed."""
        import sys

        with mock.patch("lerobot.datasets.lerobot_dataset.LeRobotDataset", side_effect=AssertionError("loaded")), \
                mock.patch("lerobot.datasets.lerobot_dataset.LeRobotDatasetMetadata", side_effect=AssertionError("loaded")), \
                mock.patch("lerobot.configs.policies.PreTrainedConfig.from_pretrained", side_effect=AssertionError("loaded")):
            self.assertRaisesRegex(ValueError, "not usable", require_usable, root)
            self.assertRaisesRegex(ValueError, "not usable", replay_rig, root)
            self.assertEqual(verify(root)["checks"], {"usable": False})
            self.assertRaisesRegex(ValueError, "not usable", offline_infer.run, Path("/nonexistent_ckpt"), root,
                                   "local/x", "cpu", 1)
            run_dir = Path(self._tmp.name) / "run_should_not_exist"
            for mod, argv in ((smoke_act, ["--dataset", str(root), "--run", str(run_dir)]),
                              (smoke_vla, ["--dataset", str(root), "--out", str(run_dir)])):
                with mock.patch.object(sys, "argv", [mod.__name__, *argv]):
                    self.assertRaisesRegex(ValueError, "not usable", mod.main)
            self.assertFalse(run_dir.exists())

    def test_only_a_finalized_recording_is_usable(self):
        robot, sources, _ = fake_rig("fake_request")
        rec = MultiViewRecorder(self.root, robot, sources, RecorderConfig(**LOOSE))
        self.assertTrue(rec.record_episode(FRAMES, "t", FakeActionSource()).accepted)
        # process killed here (no finalize): status stays "recording"
        self.assertEqual(json.loads((self.root / SIDECAR / "recording.json").read_text())["status"], "recording")
        self._assert_refused_before_loading(self.root)
        rec.finalize()
        self.assertEqual(json.loads((self.root / SIDECAR / "recording.json").read_text())["status"], "complete")
        require_usable(self.root)
        self.assertEqual(verify(self.root)["status"], "pass")
        # "complete" is final: no more episodes, no second finalize
        with self.assertRaisesRegex(RecordingFailed, "final"):
            rec.record_episode(FRAMES, "t", FakeActionSource())
        with self.assertRaisesRegex(RecordingFailed, "final"):
            rec.finalize()
        self.assertEqual(json.loads((self.root / SIDECAR / "recording.json").read_text())["status"], "complete")
        require_usable(self.root)

    def test_finalize_failure_marks_the_recording_unusable(self):
        robot, sources, _ = fake_rig("fake_request")
        rec = MultiViewRecorder(self.root, robot, sources, RecorderConfig(**LOOSE))
        rec.record_episode(FRAMES, "t", FakeActionSource())
        with mock.patch.object(rec.ds, "finalize", side_effect=OSError("disk full")):
            with self.assertRaises(RecordingFailed):
                rec.finalize()
        meta = json.loads((self.root / SIDECAR / "recording.json").read_text())
        self.assertEqual(meta["status"], "finalize_failed")
        self.assertIn("disk full", meta["finalize_failed"]["error"])
        self._assert_refused_before_loading(self.root)
        # "finalize_failed" is final: a second finalize (now without the fault) cannot make it "complete"
        with self.assertRaisesRegex(RecordingFailed, "final"):
            rec.finalize()
        with self.assertRaisesRegex(RecordingFailed, "final"):
            rec.record_episode(FRAMES, "t", FakeActionSource())
        self.assertEqual(json.loads((self.root / SIDECAR / "recording.json").read_text())["status"], "finalize_failed")
        self.assertRaisesRegex(ValueError, "not usable", require_usable, self.root)


if __name__ == "__main__":
    unittest.main()
