"""Raw-data files are never overwritten (rawfile + the recorders that use it)."""

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from rawfile import create_new, require_new
from tracker.calibrate import save_raw
from tracker.vut_client import TrackerPose, TrackingStatus

ROOT = Path(__file__).resolve().parents[1]


def _pose(i: int) -> TrackerPose:
    return TrackerPose(device_id=3, serial="S", timestamp_ns=i, recv_ns=i, position=(0.0, 0.0, float(i)),
                       orientation=(0.0, 0.0, 0.0, 1.0), velocity=(0.0, 0.0, 0.0),
                       angular_velocity=(0.0, 0.0, 0.0), flags=2, state=2,
                       tracking=TrackingStatus.POSE, valid_epoch=1)


class RawFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_require_new_refuses_existing_name(self) -> None:
        (self.dir / "a.npz").write_bytes(b"old")
        with self.assertRaises(SystemExit):
            require_new(self.dir / "a.npz")
        with self.assertRaises(SystemExit):  # np.savez would have appended .npz
            require_new(self.dir / "a", ".npz")
        self.assertEqual(require_new(self.dir / "b", ".npz"), self.dir / "b.npz")

    def test_create_new_never_replaces(self) -> None:
        old = self.dir / "sub" / "log.npz"
        old.parent.mkdir()
        old.write_bytes(b"old")
        fh, path = create_new(old)
        with fh:
            np.savez(fh, x=np.arange(3))
        self.assertEqual(path, self.dir / "sub" / "log_1.npz")
        self.assertEqual(old.read_bytes(), b"old")
        self.assertEqual(list(np.load(path)["x"]), [0, 1, 2])
        fh, path2 = create_new(old)
        fh.close()
        self.assertEqual(path2.name, "log_2.npz")

    def test_create_new_adds_suffix_and_parents(self) -> None:
        fh, path = create_new(self.dir / "x" / "y" / "rec", ".npz")
        fh.close()
        self.assertEqual(path, self.dir / "x" / "y" / "rec.npz")

    def test_calibrate_raw_saves_in_the_same_second_keep_both(self) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        a = save_raw(self.dir, "yaw", [[_pose(1)]])
        b = save_raw(self.dir, "yaw", [[_pose(2)]])
        self.assertNotEqual(a, b)
        if b.stem.startswith(f"yaw_{stamp}"):  # same second: the second one got a _1 name
            self.assertEqual(float(np.load(a)["position"][0, 2]), 1.0)
        self.assertEqual(float(np.load(b)["position"][0, 2]), 2.0)

    def test_listen_refuses_existing_out_before_recording(self) -> None:
        out = self.dir / "t.npz"
        out.write_bytes(b"old")
        r = subprocess.run([sys.executable, "-m", "tracker.listen", "--seconds", "0.1",
                            "--socket", str(self.dir / "none.sock"), "--out", str(out)],
                           cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("never overwritten", r.stderr)
        self.assertEqual(out.read_bytes(), b"old")

    def test_listen_saves_and_keeps_a_file_that_appeared_during_the_run(self) -> None:
        from tests.fake_vut_server import FakeVutServer

        server = FakeVutServer(address=str(self.dir / "vut.sock"))  # argv cannot carry an abstract name
        try:
            out = self.dir / "run"  # no suffix: saved as run.npz
            proc = subprocess.Popen([sys.executable, "-m", "tracker.listen", "--seconds", "1.5", "--quiet",
                                     "--socket", server.address, "--out", str(out)],
                                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertTrue(server.wait_client(timeout=10))
            (self.dir / "run.npz").write_bytes(b"other")  # someone takes the name mid-run
            for i in range(20):
                server.send_pose(timestamp_ns=time.monotonic_ns())
                time.sleep(0.02)
            stdout, stderr = proc.communicate(timeout=30)
        finally:
            server.close()
        self.assertEqual(proc.returncode, 0, stderr)
        self.assertEqual((self.dir / "run.npz").read_bytes(), b"other")
        saved = np.load(self.dir / "run_1.npz")
        self.assertGreater(len(saved["position"]), 0)
        self.assertIn("run_1.npz", stdout)

    def test_rokoko_record_refuses_existing_out(self) -> None:
        out = self.dir / "h.npz"
        out.write_bytes(b"old")
        r = subprocess.run([sys.executable, str(ROOT / "rokoko" / "record.py"), "--seconds", "0.1",
                            "--port", "0", "--out", str(out)],
                           cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("never overwritten", r.stderr)
        self.assertEqual(out.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
