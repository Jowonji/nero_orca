"""C1 follow-up 3 and 5: Recorder camera node choice, colour preflight and episode start gate.

Inputs are a fake sysfs tree built from the node states C1 recorded (README §2 before the SDK
run, 07_node_fix/node_state_after_sdk.txt after it) and fake LeRobot cameras. No camera, port,
robot or network is touched; the robot is the fake rig behind the production safety path.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lerobot_integration.camera_input import (
    DEFAULT_RULES,
    CameraPreflightError,
    FreshCameraSource,
    NodeRule,
    NodeSelectionError,
    VideoNode,
    check_camera_node,
    frame_problems,
    list_nodes,
    preflight,
    select_node,
)
from lerobot_integration.contract import CAMERA_BY_KEY, GLOBAL_RGB, LOCAL_RGB
from lerobot_integration.multiview import (
    SIDECAR,
    FakeActionSource,
    MultiViewRecorder,
    RecorderConfig,
    TimedSource,
    device_camera_sources,
    fake_rig,
    verify,
)
from lerobot_integration.robot import LeRobotCameraSource

# ------------------------------------------------------------------ node states recorded in C1
# name: (interface, formats). Before the SDK run (README §2): RGB = video10, Depth Z16 = video4,
# IR GREY = video6, BA81 = video8, ZED = video12. Odd nodes are metadata (no formats).
NORMAL = {
    "video0": ("Integrated Webcam", ("MJPG", "YUYV")), "video1": ("Integrated Webcam", ()),
    "video4": ("Orbbec Gemini 335 Depth Camera", ("Z16",)), "video5": ("Orbbec Gemini 335 Depth Camera", ()),
    "video6": ("Orbbec Gemini 335 monol Camera", ("GREY",)), "video7": ("Orbbec Gemini 335 monol Camera", ()),
    "video8": ("Orbbec Gemini 335 monor Camera", ("BA81",)), "video9": ("Orbbec Gemini 335 monor Camera", ()),
    "video10": ("Orbbec Gemini 335 RGB Camera", ("YUYV", "MJPG")), "video11": ("Orbbec Gemini 335 RGB Camera", ()),
    "video12": ("ZED 2i", ("YUYV",)), "video13": ("ZED 2i", ()),
}
# After pyorbbecsdk closed (07_node_fix): RGB node gone, by-id index0 -> video4 = left IR (GREY).
AFTER_SDK = {
    "video0": ("Integrated Webcam", ("MJPG", "YUYV")), "video1": ("Integrated Webcam", ()),
    "video2": ("Integrated IR Webcam", ("GREY",)), "video3": ("Integrated IR Webcam", ()),
    "video4": ("Orbbec Gemini 335 Depth Camera", ("GREY", "NV12")), "video5": ("Orbbec Gemini 335 Depth Camera", ()),
    "video6": ("Orbbec Gemini 335 Depth Camera", ("BA81", "YV12")), "video7": ("Orbbec Gemini 335 Depth Camera", ()),
    "video12": ("ZED 2i", ("YUYV",)), "video13": ("ZED 2i", ()),
}


def fake_sysfs(tmp: Path, state: dict, serials: dict | None = None) -> tuple[Path, Path, callable]:
    """sysfs/video4linux/videoN/device/interface (+ ../serial) and an empty /dev with node files."""
    sysfs, dev = tmp / "sys", tmp / "dev"
    dev.mkdir(parents=True)
    for name, (iface, _) in state.items():
        usb = sysfs / "usb" / name
        (usb / "if").mkdir(parents=True)
        (usb / "if" / "interface").write_text(iface + "\n")
        if serials and name in serials:
            (usb / "serial").write_text(serials[name] + "\n")
        (sysfs / "video4linux" / name).mkdir(parents=True)
        os.symlink(usb / "if", sysfs / "video4linux" / name / "device")
        (dev / name).touch()
    fmts = {str(dev / n): f for n, (_, f) in state.items()}
    return sysfs / "video4linux", dev, (lambda d: fmts.get(d, ()))


def colour(shape, seed):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    img[..., 0] //= 2  # channels differ -> chroma well above 1
    return img


def grey(shape, seed):
    g = np.random.default_rng(seed).integers(0, 256, size=shape[:2], dtype=np.uint8)
    return np.repeat(g[..., None], 3, axis=2)  # IR GREY node through OpenCV CONVERT_RGB


class FakeLeRobotCamera:
    """The parts of lerobot OpenCVCamera (0.4.4) the sources use; frames pushed by the test or a thread."""

    def __init__(self, path, raw_shape, fourcc="YUYV", seed=0):
        self.config = SimpleNamespace(index_or_path=path, fourcc=fourcc)
        self.raw_shape, self.seed = raw_shape, seed
        self.frame_lock, self.new_frame_event = threading.Lock(), threading.Event()
        self.latest_frame = self.latest_timestamp = None
        self.n = 0
        self.make = colour
        self._stop = threading.Event()
        self.stalled = threading.Event()
        self.thread = None

    def push(self, img=None, age_s=0.0):
        img = self.make(self.raw_shape, self.seed * 100000 + self.n) if img is None else img
        self.n += 1
        with self.frame_lock:
            self.latest_frame, self.latest_timestamp = img, time.perf_counter() - age_s
        self.new_frame_event.set()
        return img

    def async_read(self, timeout_ms=200):  # lerobot 0.4.4 semantics
        if not self.new_frame_event.wait(timeout_ms / 1000):
            raise TimeoutError("timeout")
        with self.frame_lock:
            f = self.latest_frame
            self.new_frame_event.clear()
        return f

    def start(self, fps=30):
        def loop():
            while not self._stop.is_set():
                if not self.stalled.is_set():
                    self.push()
                time.sleep(1 / fps)
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self.thread:
            self.thread.join(1)


ZED_RAW, GEM_RAW = (360, 1280, 3), (480, 640, 3)  # contract shapes after the left-half crop


class NodeSelectionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def nodes(self, state, serials=None):
        sysfs, dev, fmts = fake_sysfs(self.tmp / str(len(list(self.tmp.iterdir()))), state, serials)
        return list_nodes(sysfs, str(dev), fmts), dev

    def test_normal_state_selects_rgb_nodes_only(self):
        nodes, dev = self.nodes(NORMAL)
        self.assertEqual(select_node(nodes, DEFAULT_RULES[LOCAL_RGB]).path, str(dev / "video10"))
        self.assertEqual(select_node(nodes, DEFAULT_RULES[GLOBAL_RGB]).path, str(dev / "video12"))

    def test_after_sdk_state_refuses_local(self):
        nodes, _ = self.nodes(AFTER_SDK)
        with self.assertRaisesRegex(NodeSelectionError, r"0 node\(s\).*video4: Orbbec Gemini 335 Depth Camera \[GREY NV12\]"):
            select_node(nodes, DEFAULT_RULES[LOCAL_RGB])

    def test_ir_depth_and_metadata_nodes_never_match(self):
        nodes, _ = self.nodes(NORMAL)
        for fourcc in ("GREY", "Z16", "BA81"):
            with self.assertRaises(NodeSelectionError):
                select_node(nodes, NodeRule("Gemini 335 RGB Camera", fourcc))
        with self.assertRaises(NodeSelectionError):  # the depth interface has no YUYV node
            select_node(nodes, NodeRule("Gemini 335 Depth Camera", "YUYV"))

    def test_two_rgb_candidates_refused_serial_disambiguates(self):
        state = dict(NORMAL, video14=("Orbbec Gemini 335 RGB Camera", ("YUYV",)))
        nodes, dev = self.nodes(state, serials={"video10": "CP0H953001AR", "video14": "OTHER"})
        with self.assertRaisesRegex(NodeSelectionError, r"2 node\(s\)"):
            select_node(nodes, DEFAULT_RULES[LOCAL_RGB])
        got = select_node(nodes, NodeRule("Gemini 335 RGB Camera", "YUYV", serial="CP0H953001AR"))
        self.assertEqual(got.path, str(dev / "video10"))

    def test_camera_must_be_on_the_selected_node(self):
        nodes, dev = self.nodes(NORMAL)
        node = select_node(nodes, DEFAULT_RULES[LOCAL_RGB])
        link = self.tmp / "by-id-index0"
        os.symlink(dev / "video10", link)  # by-id link that resolves to the RGB node: accepted
        check_camera_node(FakeLeRobotCamera(str(link), GEM_RAW), node, "YUYV")
        cases = {"index": FakeLeRobotCamera(0, GEM_RAW), "ir node": FakeLeRobotCamera(str(dev / "video6"), GEM_RAW),
                 "mjpg": FakeLeRobotCamera(str(dev / "video10"), GEM_RAW, fourcc="MJPG")}
        os.remove(link)
        os.symlink(dev / "video4", link)  # the same by-id name after the SDK run -> IR / depth node
        cases["stale by-id"] = FakeLeRobotCamera(str(link), GEM_RAW)
        for name, cam in cases.items():
            with self.subTest(name), self.assertRaises(NodeSelectionError):
                check_camera_node(cam, node, "YUYV")

    def test_device_camera_sources_refuses_after_sdk_and_wrong_node(self):
        nodes, dev = self.nodes(NORMAL)
        zed, gem = FakeLeRobotCamera(str(dev / "video12"), ZED_RAW), FakeLeRobotCamera(str(dev / "video10"), GEM_RAW)
        src = device_camera_sources(zed, gem, nodes=nodes)
        self.assertEqual(src[LOCAL_RGB].node.path, str(dev / "video10"))
        self.assertEqual({s.provenance for s in src.values()}, {"device"})
        with self.assertRaises(NodeSelectionError):
            device_camera_sources(zed, FakeLeRobotCamera(str(dev / "video4"), GEM_RAW), nodes=nodes)
        after, dev2 = self.nodes(AFTER_SDK)
        with self.assertRaises(NodeSelectionError):
            device_camera_sources(FakeLeRobotCamera(str(dev2 / "video12"), ZED_RAW),
                                  FakeLeRobotCamera(str(dev2 / "video4"), GEM_RAW), nodes=after)


class FrameCheckTest(unittest.TestCase):
    def test_frame_rules(self):
        shape = (480, 640, 3)
        self.assertEqual(frame_problems(colour(shape, 1), shape), [])
        self.assertIn("grey frame", " ".join(frame_problems(grey(shape, 1), shape)))
        near = grey(shape, 2)
        near[::2, ::2, 0] = np.clip(near[::2, ::2, 0].astype(int) + 1, 0, 255)  # chroma ~0.1
        self.assertIn("chroma", " ".join(frame_problems(near, shape)))
        self.assertIn("flat frame", " ".join(frame_problems(np.zeros(shape, np.uint8), shape)))
        self.assertIn("shape", " ".join(frame_problems(colour((376, 672, 3), 1), (360, 640, 3))))
        self.assertIn("HxWx3", " ".join(frame_problems(np.zeros((480, 640), np.uint8))))
        self.assertIn("HxWx3", " ".join(frame_problems(np.zeros(shape, np.uint16))))

    def test_preflight_refuses_repeat_and_read_failure(self):
        class Rep:
            def read_frame(self, img=colour((480, 640, 3), 3)):
                from lerobot_integration.multiview import CameraFrame
                return CameraFrame(img, time.monotonic())

        class Fail:
            def read_frame(self):
                raise TimeoutError("no frame")

        for name, s, msg in (("repeat", Rep(), "repeated"), ("fail", Fail(), "failed")):
            with self.subTest(name), self.assertRaisesRegex(CameraPreflightError, msg):
                preflight({LOCAL_RGB: TimedSource(s, "device")}, frames=3)


class StartGateTest(unittest.TestCase):
    def test_flagged_frame_from_before_begin_is_discarded(self):
        cam = FakeLeRobotCamera("/dev/null", GEM_RAW)
        old = cam.push(age_s=0.5)  # last frame before a stall, still flagged new
        src = FreshCameraSource(cam, timeout_s=0.3)
        src.begin(time.monotonic())
        threading.Timer(0.05, cam.push).start()
        img, _ = src.read()
        self.assertFalse(np.array_equal(img, old))
        self.assertEqual(src.discarded_before_begin, 1)

    def test_no_frame_after_begin_is_missing(self):
        cam = FakeLeRobotCamera("/dev/null", GEM_RAW)
        cam.push(age_s=0.5)
        src = FreshCameraSource(cam, timeout_s=0.1)
        src.begin(time.monotonic())
        with self.assertRaises(TimeoutError):
            src.read()

    def test_fresh_frame_just_before_begin_is_used(self):
        cam = FakeLeRobotCamera("/dev/null", GEM_RAW)
        fresh = cam.push(age_s=0.03)  # captured 30 ms before the start: valid, no extra wait
        src = FreshCameraSource(cam, timeout_s=0.1)
        src.begin(time.monotonic())
        img, _ = src.read()
        self.assertTrue(np.array_equal(img, fresh))
        self.assertEqual(src.discarded_before_begin, 0)

    def test_old_capture_refused_and_old_wrapper_accepts_it(self):
        cam = FakeLeRobotCamera("/dev/null", GEM_RAW)
        cam.push(age_s=5.0)  # captured 5 s ago, still flagged new (camera stalled since)
        with self.assertRaisesRegex(RuntimeError, "stale frame"):
            FreshCameraSource(cam).read()
        cam.push(age_s=5.0)
        img, stamp = LeRobotCameraSource(cam).read()  # existing wrapper: stamped at read
        self.assertLess(time.monotonic() - stamp, 0.2)  # passes the robot's 0.2 s image-age gate

    def test_left_half_crop_and_requires_capture_stamp(self):
        cam = FakeLeRobotCamera("/dev/null", ZED_RAW)
        cam.push()
        img, _ = FreshCameraSource(cam, crop="left_half").read()
        self.assertEqual(img.shape, (360, 640, 3))
        with self.assertRaises(TypeError):
            FreshCameraSource(SimpleNamespace(async_read=lambda: None))


class RecorderDeviceInputTest(unittest.TestCase):
    """Device-provenance views on fake cameras behind the fake rig (no_send, fake_request label)."""

    FRAMES = 6
    CFG = dict(fps=15, max_period_error_s=1.0, preflight_frames=3)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        sysfs, dev, fmts = fake_sysfs(self.tmp / "s", NORMAL)
        self.nodes, self.dev = list_nodes(sysfs, str(dev), fmts), dev
        self.cams = []

    def tearDown(self):
        for c in self.cams:
            c.stop()
        self._tmp.cleanup()

    def rig(self, gem_make=colour, zed_raw=ZED_RAW):
        robot, _, (nero_dev, orca_dev) = fake_rig("fake_request")
        zed = FakeLeRobotCamera(str(self.dev / "video12"), zed_raw, seed=1)
        gem = FakeLeRobotCamera(str(self.dev / "video10"), GEM_RAW, seed=2)
        gem.make = gem_make
        self.cams += [zed.start(15), gem.start(30)]
        time.sleep(0.15)
        sources = device_camera_sources(zed, gem, nodes=self.nodes)
        robot.cameras = sources
        return robot, sources, zed, gem, (nero_dev, orca_dev)

    def test_ir_or_wrong_shape_refused_before_dataset_and_no_dispatch(self):
        for name, kw in (("ir", dict(gem_make=grey)), ("zed 376x672", dict(zed_raw=(376, 1344, 3)))):
            with self.subTest(name):
                robot, sources, *_ = self.rig(**kw)
                root = self.tmp / f"ds_{name.split()[0]}"
                with self.assertRaises(CameraPreflightError) as cm:
                    MultiViewRecorder(root, robot, sources, RecorderConfig(**self.CFG))
                self.assertFalse(root.exists())  # nothing written
                self.assertIsNone(robot.last_dispatch)  # no action path entered
                self.assertIn("grey" if name == "ir" else "shape", str(cm.exception))

    def test_clean_record_then_stall_between_episodes_and_ir_mid_episode(self):
        robot, sources, zed, gem, _ = self.rig()
        root = self.tmp / "ds"
        rec = MultiViewRecorder(root, robot, sources, RecorderConfig(**self.CFG))
        act = FakeActionSource()
        ok1 = rec.record_episode(self.FRAMES, "t", act)

        # Camera stalls after the episode: its last frame stays flagged new, then it stays silent.
        gem.stalled.set()
        time.sleep(0.05)
        gem.push()  # one more frame, then silence (flag left set, nobody reads)
        time.sleep(0.4)
        stalled = rec.record_episode(self.FRAMES, "t", act)

        # Camera resumes: the start gate takes the first frame captured after the episode began.
        gem.stalled.clear()
        time.sleep(0.1)
        ok2 = rec.record_episode(self.FRAMES, "t", act)

        # IR-like grey frames appear during an episode -> rejected at that step.
        gem.make = grey
        ir = rec.record_episode(self.FRAMES, "t", act)
        rec.finalize()

        self.assertTrue(ok1.accepted, ok1.reasons)
        self.assertFalse(stalled.accepted)
        self.assertIn("local_rgb: read failed", " ".join(stalled.reasons))
        self.assertTrue(ok2.accepted, ok2.reasons)
        self.assertFalse(ir.accepted)
        self.assertIn("grey frame", " ".join(ir.reasons))
        meta = json.loads((root / SIDECAR / "recording.json").read_text())
        self.assertTrue(meta["camera_preflight"]["passed"])
        self.assertEqual(meta["cameras"][LOCAL_RGB]["node"]["path"], str(self.dev / "video10"))
        self.assertEqual(meta["cameras"][GLOBAL_RGB]["node"]["interface"], "ZED 2i")
        self.assertFalse(meta["real_training_eligible"])  # fake devices, request label
        rep = verify(root)
        self.assertEqual(rep["status"], "pass", rep)
        self.assertEqual([a["episode_index"] for a in rep["attempts"]], [0, None, 1, None])

    def test_step0_reuse_of_pre_start_frame_rejected(self):
        """A source without capture stamps that hands back the frame it gave before the start."""
        robot, sources, zed, gem, _ = self.rig()
        rec = MultiViewRecorder(self.tmp / "ds", robot, sources, RecorderConfig(**self.CFG))
        ok = rec.record_episode(self.FRAMES, "t", FakeActionSource())
        last = sources[LOCAL_RGB].last.image

        class Replays:  # first read after the start returns the last pre-start frame again
            seq_contract = "none"

            def __init__(self, inner):
                self.inner, self.first = inner, True

            def read(self):
                if self.first:
                    self.first = False
                    return last, time.monotonic()
                return self.inner.read()

        sources[LOCAL_RGB].source = Replays(sources[LOCAL_RGB].source)
        bad = rec.record_episode(self.FRAMES, "t", FakeActionSource())
        rec.finalize()
        self.assertTrue(ok.accepted, ok.reasons)
        self.assertFalse(bad.accepted)
        self.assertIn("frame reused from before the episode start", " ".join(bad.reasons))

    def test_device_view_without_verified_node_refused(self):
        robot, sources, *_ = self.rig()
        sources[LOCAL_RGB].node = None
        with self.assertRaisesRegex(ValueError, "verified node"):
            MultiViewRecorder(self.tmp / "ds", robot, sources, RecorderConfig(**self.CFG))


if __name__ == "__main__":
    unittest.main()
