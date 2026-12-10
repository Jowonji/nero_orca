"""H3-HAND-PRECHECK-01: the Orca final send boundary (``OrcaOutput.send`` → device ``send_deg`` →
SDK goal write per waypoint) refuses every new hand command once a stop / fault is signalled: queued
items, a candidate computed before the stop, stale candidates after feedback recovery, go_home, the
close-time zero move. Fake devices and a fake SDK hand (the real ``BaseHand`` interpolation) only:
no port, no robot, no hand. Orca real stays blocked in the real_follow CLI."""

from __future__ import annotations

import math
import queue
import threading
import time
import unittest
from unittest import mock

import combined_sink
import hardware
from hardware import FakeOrca, OrcaOutput
from tracker import real_follow as rf
from tests.h0_fakes import FEETECH_READ, ServoSerial, cleanup_hand_config, hand_config_path, register
from tests.test_real_follow import DT, Rig, hand_with, orca_config


def tearDownModule() -> None:
    cleanup_hand_config()


def neutral(cfg) -> dict[str, float]:
    return {j: float(v) for j, v in cfg.neutral_position.items()}


class SlowOrca(FakeOrca):
    """FakeOrca whose send_deg waits on ``release`` (a send on the wire while a stop arrives)."""

    def __init__(self, cfg, deg) -> None:
        super().__init__(cfg, deg)
        self.entered, self.release = threading.Event(), threading.Event()

    def send_deg(self, positions, num_steps=1):
        self.entered.set()
        assert self.release.wait(5.0)
        super().send_deg(positions, num_steps)


class OrcaOutputGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = orca_config()

    def make(self, dev=None) -> tuple[OrcaOutput, FakeOrca]:
        dev = dev or FakeOrca(self.cfg, neutral(self.cfg))
        out = OrcaOutput("real", dev)
        out.connect()
        return out, dev

    def test_block_refuses_every_later_send_and_stays_latched(self) -> None:
        out, dev = self.make()
        self.assertTrue(out.send({"index_mcp": 10.0}))
        self.assertTrue(out.block_sends("stop"))
        out.block_sends("later reason")  # latched: first reason kept, never reopened
        for _ in range(5):
            self.assertFalse(out.send({"index_mcp": 30.0}))
        self.assertEqual(len(dev.sent), 1)
        self.assertEqual(out.send_blocked, "stop")
        self.assertEqual(out.send_counts, {"attempts": 6, "refused": 5, "device_sends": 1, "interrupted": 0})

    def test_block_waits_for_the_send_on_the_wire_then_nothing_starts(self) -> None:
        out, dev = self.make(SlowOrca(self.cfg, neutral(self.cfg)))
        t = threading.Thread(target=out.send, args=({"index_mcp": 20.0},))
        t.start()
        self.assertTrue(dev.entered.wait(5.0))
        done = []
        blocker = threading.Thread(target=lambda: done.append(out.block_sends("stop")))
        blocker.start()
        time.sleep(0.05)
        self.assertEqual(done, [])  # still waiting for the send in progress
        self.assertEqual(out.send_blocked, "stop")  # but already latched: nothing new may start
        dev.release.set()
        t.join(5.0)
        blocker.join(5.0)
        self.assertEqual(done, [True])
        self.assertFalse(out.send({"index_mcp": 40.0}))
        self.assertEqual([s["index_mcp"] for s in dev.sent], [20.0])  # the in-flight call completed

    def test_block_without_wait_takes_no_lock(self) -> None:
        """Signal-handler form: returns at once even while a send holds the boundary."""
        out, dev = self.make(SlowOrca(self.cfg, neutral(self.cfg)))
        t = threading.Thread(target=out.send, args=({"index_mcp": 20.0},))
        t.start()
        self.assertTrue(dev.entered.wait(5.0))
        t0 = time.monotonic()
        self.assertTrue(out.block_sends("SIGINT", wait=False))
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertFalse(out.block_sends("x", timeout=0.05))  # wait form times out while the send holds
        dev.release.set()
        t.join(5.0)
        self.assertFalse(out.send({"index_mcp": 40.0}))

    def test_shadow_and_sim_never_reach_a_device_send(self) -> None:
        dev = FakeOrca(self.cfg, neutral(self.cfg))
        out = OrcaOutput("shadow", dev)
        out.connect()
        self.assertTrue(out.send({"index_mcp": 10.0}))
        self.assertEqual((dev.sent, dev.enabled, out.send_counts["device_sends"]), ([], False, 0))


FAKE_RATIO = 0.01  # rad of motor per joint degree (fake calibration)
FAKE_POS_SCALE = 2.0 * math.pi / 4096  # Feetech: rad per tick


class FakeSdkHand:
    """Stand-in for orca_core.OrcaHand with the installed SDK's goal path: the real BaseHand
    ``set_joint_positions`` / ``set_zero_position`` waypoint loop → ``_set_joint_positions`` →
    ``_joint_to_motor_pos`` (preparation) → ``_set_motor_pos`` (SDK motor lock) → motor client
    ``write_desired_pos`` (the fake transport: one goal set per call). Torque / disconnect are
    recorded calls only; they say nothing about the device's real torque state.

    Reads: a Feetech-shaped client (``packet_handler.read2ByteTxRx`` per motor, ``port_handler`` with
    ``is_open`` / ``is_using`` / ``ser``) so ``OrcaCoreHand`` installs the real strict reader; the SDK
    side (``get_motor_pos`` under the motor lock, ``_motor_to_joint_pos``, limits, ratios, wrap
    offsets) is a linear fake calibration (motor = (joint - ROM low) * FAKE_RATIO, limits = the ROM).
    ``silent``: motor ids that do not answer. Close faults: ``torque_raises``, ``disconnect_result``,
    ``disconnect_leaves_port_open``, ``disconnect_raises``."""

    def __new__(cls, model_path=None):
        from threading import RLock
        from types import SimpleNamespace

        from orca_core.base_hand import BaseHand
        from orca_core.hardware.feetech import COMM_RX_TIMEOUT, COMM_SUCCESS

        class _Packets:
            def __init__(self, hand) -> None:
                self.hand = hand

            def read2ByteTxRx(self, motor_id, address):
                h = self.hand
                h.bus_reads += 1
                if h.in_read is not None and h.bus_reads % len(h.config.motor_ids) == 1:
                    h.in_read(h.bus_reads)
                if motor_id in h.silent:
                    return 0, COMM_RX_TIMEOUT, 0
                return h.ticks(motor_id), COMM_SUCCESS, 0

            @staticmethod
            def scs_tohost(value, bit):
                return -(value & ~(1 << bit)) if value & (1 << bit) else value

        class _Client:
            def __init__(self, hand) -> None:
                self.hand = hand
                self.motor_ids = list(hand.config.motor_ids)
                self.pos_scale = FAKE_POS_SCALE
                self.packet_handler = _Packets(hand)
                self.port_handler = SimpleNamespace(is_open=True, is_using=False, ser=SimpleNamespace(is_open=True))
                self._connected = True

            @staticmethod
            def _normalize_position(ticks):
                return ticks

            def read_pos_vel_cur(self):  # replaced by OrcaCoreHand.connect (strict reader)
                raise AssertionError("SDK read used instead of the strict reader")

            def write_desired_pos(self, motor_ids, positions) -> None:
                h = self.hand
                h.log("transport_start")
                if h.in_transport is not None:
                    h.in_transport(len(h.writes) + 1)
                h.writes.append(dict(zip(motor_ids, positions)))
                h.log("transport_write")

        class _Hand(BaseHand):
            def __init__(self) -> None:
                super().__init__(config=orca_config())
                cfg = self.config
                self.calibrated = True
                self._motor_lock = RLock()
                self._motor_client = None
                self.pose = neutral(cfg)
                self.writes: list[dict] = []
                self.events: list[str] = []
                self._events_lock = threading.Lock()
                self.in_prep = None  # hook(n): inside preparation of the n-th goal set
                self.in_transport = None  # hook(n): transport entered for the n-th goal set
                self.in_read = None  # hook(n): a reading's first motor READ (inside the SDK motor lock)
                self.preps = 0
                self.bus_reads = 0
                self.silent: set[int] = set()
                self.raw_ticks: dict[int, int] = {}  # per-motor register override (signed ticks)
                self.torque_raises: BaseException | None = None
                self.disconnect_result = (True, "ok")
                self.disconnect_leaves_port_open = False
                self.disconnect_raises: BaseException | None = None
                self.motor_limits_dict = {
                    m: (0.0, (cfg.joint_roms_dict[j][1] - cfg.joint_roms_dict[j][0]) * FAKE_RATIO)
                    for m, j in cfg.motor_to_joint_dict.items()}
                self.calibration = SimpleNamespace(joint_to_motor_ratios_dict={m: FAKE_RATIO for m in cfg.motor_ids})
                self._wrap_offsets_dict = {m: 0.0 for m in cfg.motor_ids}

            def log(self, event: str) -> None:
                with self._events_lock:
                    self.events.append(event)

            def ticks(self, motor_id) -> int:
                if motor_id in self.raw_ticks:
                    t = int(self.raw_ticks[motor_id])
                    return t if t >= 0 else 0x8000 | -t
                joint = self.config.motor_to_joint_dict[motor_id]
                lo, hi = self.motor_limits_dict[motor_id]
                pos = (self.pose[joint] - self.config.joint_roms_dict[joint][0]) * FAKE_RATIO
                return int(min(max(round(pos / FAKE_POS_SCALE), math.ceil(lo / FAKE_POS_SCALE)),
                               math.floor(hi / FAKE_POS_SCALE)))

            def connect(self):
                self._motor_client = _Client(self)
                return True, "fake"

            def init_joints(self):
                self.log("torque_on")

            def get_motor_pos(self):  # as HardwareHand.get_motor_pos
                with self._motor_lock:
                    return self._motor_client.read_pos_vel_cur()[0]

            def _motor_to_joint_pos(self, motor_pos):
                out = {}
                for idx, pos in enumerate(motor_pos):
                    m = self.config.motor_ids[idx]
                    j = self.config.motor_to_joint_dict[m]
                    out[j] = self.config.joint_roms_dict[j][0] + (pos - self._wrap_offsets_dict[m]) / FAKE_RATIO
                return out

            def _get_joint_positions(self):
                from orca_core import OrcaJointPositions

                return OrcaJointPositions.from_dict(dict(self.pose))

            def _joint_to_motor_pos(self, joint_pos: dict) -> dict:
                self.preps += 1
                if self.in_prep is not None:
                    self.in_prep(self.preps)
                return {i + 1: float(v) for i, v in enumerate(joint_pos.values()) if v is not None}

            def _set_joint_positions(self, joint_pos):  # as HardwareHand: convert, then write
                self._set_motor_pos(self._joint_to_motor_pos(joint_pos.as_dict()))
                self.pose.update({k: v for k, v in joint_pos.as_dict().items() if v is not None})
                return True

            def _set_motor_pos(self, desired_pos, rel_to_current=False):
                with self._motor_lock:
                    self._motor_client.write_desired_pos(list(desired_pos), list(desired_pos.values()))

            def disable_torque(self, motor_ids=None):
                with self._motor_lock:
                    self.log("torque_off")
                    if self.torque_raises is not None:
                        raise self.torque_raises

            def disconnect(self):  # as HardwareHand.disconnect: torque off, then close the port
                if self.disconnect_raises is not None:
                    self.log("disconnect")
                    raise self.disconnect_raises
                try:
                    with self._motor_lock:
                        self.disable_torque()
                        self.log("disconnect")
                        client = self._motor_client
                        if self.disconnect_result[0] and not self.disconnect_leaves_port_open:
                            client.port_handler.is_open = False
                            client.port_handler.ser.is_open = False
                            client._connected = False
                    return self.disconnect_result
                except Exception as e:  # the SDK's own conversion
                    return False, f"Disconnection failed: {e}"

        return _Hand()


class OrcaCoreHandBoundaryTest(unittest.TestCase):
    """The SDK transport entry (``_set_motor_pos``) is the boundary: preparation vs transport."""

    def make(self) -> tuple[OrcaOutput, object]:
        with mock.patch("orca_core.OrcaHand", FakeSdkHand):
            dev = hardware.OrcaCoreHand("unused.yaml")
        sdk = dev._hand
        out = OrcaOutput("real", dev)
        out.connect()  # connect + enable (recorded torque on)
        self.addCleanup(lambda: out.close())
        return out, sdk

    def start_send(self, out, target, num_steps=1) -> tuple[threading.Thread, list]:
        result: list = []
        t = threading.Thread(target=lambda: result.append(out.send(target, num_steps=num_steps)), daemon=True)
        t.start()
        return t, result

    def test_stop_during_sdk_preparation_sends_nothing(self) -> None:
        """Counterexample 1 (Codex): the send passed every check and is in the SDK's joint→motor
        preparation when a non-waiting stop completes; it must not reach the transport."""
        out, sdk = self.make()
        in_prep, go = threading.Event(), threading.Event()
        sdk.in_prep = lambda n: (in_prep.set(), go.wait(5.0))
        t, result = self.start_send(out, dict(sdk.pose, index_mcp=30.0))
        self.assertTrue(in_prep.wait(5.0))
        self.assertTrue(out.block_sends("stop", wait=False))
        sdk.log("stop_returned")
        go.set()
        t.join(5.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(sdk.writes, [])  # fake transport: 0 goal sets
        self.assertEqual(sdk.events, ["torque_on", "stop_returned"])
        self.assertEqual(result, [False])
        self.assertEqual(out.send_counts["interrupted"], 1)

    def test_goal_set_in_transport_completes_and_no_later_waypoint(self) -> None:
        """The one limit: a goal set already in the transport when the stop arrives completes; the
        following waypoints of the same move are not sent."""
        out, sdk = self.make()
        entered, go = threading.Event(), threading.Event()
        sdk.in_transport = lambda n: (entered.set(), go.wait(5.0)) if n == 3 else None
        t, result = self.start_send(out, dict(sdk.pose, index_mcp=sdk.pose["index_mcp"] + 30.0), num_steps=10)
        self.assertTrue(entered.wait(5.0))
        out.block_sends("stop", wait=False)
        sdk.log("stop_returned")
        go.set()
        t.join(5.0)
        self.assertEqual(len(sdk.writes), 3)  # 11 waypoints planned: 2 before, the 3rd in transport
        tail = sdk.events[sdk.events.index("stop_returned"):]
        self.assertEqual(tail, ["stop_returned", "transport_write"])  # only the set already entered
        self.assertEqual(result, [False])

    def test_waiting_stop_returns_after_the_entered_set(self) -> None:
        """``block_sends(wait=True)`` (loop exit, not a callback): once it returns nothing more is written."""
        out, sdk = self.make()
        entered, go = threading.Event(), threading.Event()
        sdk.in_transport = lambda n: (entered.set(), go.wait(5.0))
        t, _ = self.start_send(out, dict(sdk.pose, index_mcp=30.0))
        self.assertTrue(entered.wait(5.0))
        done = threading.Event()
        threading.Thread(target=lambda: (out.block_sends("stop"), sdk.log("stop_returned"), done.set()),
                         daemon=True).start()
        self.assertFalse(done.wait(0.1))
        go.set()
        self.assertTrue(done.wait(5.0))
        t.join(5.0)
        self.assertEqual(sdk.events[-2:], ["transport_write", "stop_returned"])

    def test_close_waits_out_a_hung_send_without_cleanup(self) -> None:
        """Counterexample 2 (Codex): close times out on a send that does not return. No torque off,
        disconnect or zero move starts; close reports the teardown as incomplete."""
        out, sdk = self.make()
        entered, go = threading.Event(), threading.Event()
        sdk.in_transport = lambda n: (entered.set(), go.wait(10.0))
        t, _ = self.start_send(out, dict(sdk.pose, index_mcp=30.0))
        self.assertTrue(entered.wait(5.0))
        out.block_sends("stop", wait=False)
        with mock.patch.object(hardware, "ORCA_CLOSE_WAIT_S", 0.2), self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(sdk.events, ["torque_on", "transport_start"])  # nothing after the hung call
        self.assertEqual(len(sdk.writes), 0)
        self.assertIn("send", out.close_incomplete)
        go.set()  # test cleanup: let the fake call return
        t.join(5.0)

    def test_send_released_after_timeout_then_one_ordered_cleanup(self) -> None:
        out, sdk = self.make()
        entered, go = threading.Event(), threading.Event()
        sdk.in_transport = lambda n: (entered.set(), go.wait(10.0))
        t, _ = self.start_send(out, dict(sdk.pose, index_mcp=30.0))
        self.assertTrue(entered.wait(5.0))
        out.block_sends("stop", wait=False)
        with mock.patch.object(hardware, "ORCA_CLOSE_WAIT_S", 0.2), self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        go.set()
        t.join(5.0)
        self.assertTrue(out.close())  # retried once the send returned
        self.assertTrue(out.close())  # already closed: no second cleanup
        self.assertEqual(sdk.events, ["torque_on", "transport_start", "transport_write",
                                      "torque_off", "torque_off", "disconnect"])
        self.assertEqual(len(sdk.writes), 1)  # the entered set only, no zero move (stopped)
        self.assertIsNone(out.close_incomplete)
        self.assertFalse(out.send(dict(sdk.pose)))

    def test_close_during_send_waits_then_cleans_up_in_order(self) -> None:
        """Baseline close (no stop): the send in progress finishes first, then the legacy zero move,
        then torque off and disconnect; nothing interleaves with the send."""
        out, sdk = self.make()
        entered, go = threading.Event(), threading.Event()
        sdk.in_transport = lambda n: (entered.set(), go.wait(5.0)) if n == 1 else None
        t, _ = self.start_send(out, dict(sdk.pose, index_mcp=30.0))
        self.assertTrue(entered.wait(5.0))
        closed: list = []
        c = threading.Thread(target=lambda: closed.append(out.close()), daemon=True)
        c.start()
        c.join(0.1)
        self.assertEqual(sdk.events, ["torque_on", "transport_start"])  # close is waiting
        go.set()
        t.join(5.0)
        c.join(10.0)
        self.assertEqual(closed, [True])
        ev = sdk.events
        self.assertEqual(ev[:3], ["torque_on", "transport_start", "transport_write"])
        self.assertEqual(ev[-3:], ["torque_off", "torque_off", "disconnect"])
        self.assertEqual(len(sdk.writes), 1 + 26)  # the send, then STEPS_TO_NEUTRAL + 1 zero waypoints
        self.assertTrue(all(v == 0.0 for v in sdk.writes[-1].values()))

    def test_direct_device_send_refused_when_blocked(self) -> None:
        out, sdk = self.make()
        out.block_sends("fault")
        with self.assertRaises(hardware.OrcaSendBlocked):
            out._device.send_deg({"index_mcp": 10.0})
        self.assertEqual(sdk.writes, [])

    def test_stopped_close_has_no_zero_move(self) -> None:
        out, sdk = self.make()
        out.block_sends("stop")
        self.assertTrue(out.close())
        self.assertEqual(sdk.writes, [])
        self.assertEqual(sdk.events, ["torque_on", "torque_off", "torque_off", "disconnect"])


class SinkBoundaryTest(Rig):
    """real_follow sink with a FakeOrca in real mode (ORCA_REAL_BLOCKED lifted only to observe)."""

    def build_real(self):
        with mock.patch.object(rf, "ORCA_REAL_BLOCKED", False):
            self.build(orca_mode="real")
        self.run_ticks(0.3, hand=hand_with(self.cfg, index_mcp=20.0))
        self.assertGreater(len(self.orca.sent), 0)
        return len(self.orca.sent)

    def test_orca_real_still_blocked_in_cli(self) -> None:
        self.assertTrue(rf.ORCA_REAL_BLOCKED)
        with self.assertRaises(rf.PreflightError):
            rf.check_outputs("shadow", "real")

    def test_stop_signal_during_ik_solve_blocks_the_computed_candidate(self) -> None:
        """A stop arriving after the tick's checks (inside dispatch, before the hand send)."""
        h0 = self.build_real()
        stop = rf.HaltEvent(self.sink)
        real_solve = self.ik.solve

        def solve(*a, **kw):
            stop.set()  # e.g. SIGINT / status-thread stop while the IK runs
            return real_solve(*a, **kw)

        with mock.patch.object(self.ik, "solve", side_effect=solve):
            self.loop.tick()
        self.assertEqual(len(self.orca.sent), h0)
        self.assertEqual(self.sink.hand_send_counts["refused"], 1)
        self.assertEqual(self.sink.hand_output_stopped, "stop signal")

    def test_viewer_error_inside_dispatch_blocks_the_send(self) -> None:
        h0 = self.build_real()
        real_solve = self.ik.solve

        def solve(*a, **kw):  # the viewer thread fails while this dispatch is under way
            self.sink._viewer = mock.Mock(is_running=lambda: True)
            with mock.patch.object(self.sink, "_copy_view_state", side_effect=OSError("idle refresh failed")), \
                    self.assertLogs(combined_sink.logger, "ERROR"):
                self.sink._viewer_loop()
            return real_solve(*a, **kw)

        with mock.patch.object(self.ik, "solve", side_effect=solve):
            self.loop.tick()
        self.sink._viewer = None
        self.assertEqual(len(self.orca.sent), h0)
        self.assertIsInstance(self.sink.viewer_error, OSError)
        self.assertTrue(self.sink.hand_output_stopped.startswith("viewer error"))
        with self.assertLogs(rf.logger, "ERROR"):
            self.assertFalse(self.loop.tick())  # next tick fail-stops as before

    def test_viewer_error_latches_before_it_is_visible(self) -> None:
        self.build_real()
        seen = []
        real_block = self.sink._orca.block_sends
        self.sink._orca.block_sends = lambda *a, **k: (seen.append(self.sink.viewer_error), real_block(*a, **k))[1]
        self.sink._viewer = mock.Mock(is_running=lambda: True)
        with mock.patch.object(self.sink, "_copy_view_state", side_effect=OSError("x")), \
                self.assertLogs(combined_sink.logger, "ERROR"):
            self.sink._viewer_loop()
        self.sink._viewer = None
        self.assertEqual(seen, [None])

    def test_queued_and_stale_candidates_after_stop_are_refused(self) -> None:
        h0 = self.build_real()
        rf.HaltEvent(self.sink).set()
        for deg in (30.0, 40.0, 50.0):  # queued glove commands
            self.actions.put(hand_with(self.cfg, index_mcp=deg))
        self.run_ticks(0.5, hand=hand_with(self.cfg, index_mcp=60.0))
        self.sink.dispatch_action(hand_with(self.cfg, index_mcp=70.0))  # direct, bypassing the loop
        self.assertEqual(len(self.orca.sent), h0)
        # the hand feedback "recovers" (it never failed here) and the glove is live: still latched
        self.orca.deg["index_mcp"] = float("nan")
        self.run_ticks(0.2, hand=hand_with(self.cfg, index_mcp=80.0))
        self.orca.deg["index_mcp"] = 20.0
        self.run_ticks(0.3, hand=hand_with(self.cfg, index_mcp=90.0))
        self.assertEqual(len(self.orca.sent), h0)
        self.assertGreater(self.sink.hand_send_counts["refused"], 0)
        self.sink.go_home()  # home also passes the boundary
        self.assertEqual(len(self.orca.sent), h0)

    def test_fail_stop_paths_latch_the_output(self) -> None:
        from orca_teleop.pipeline import _SHUTDOWN

        for name, trigger in (
            ("exception", lambda: mock.patch.object(self.ik, "solve", side_effect=RuntimeError("boom"))),
            ("shutdown", None),
        ):
            with self.subTest(name):
                self.build_real()
                if trigger is None:
                    self.actions.put(_SHUTDOWN)
                    self.assertFalse(self.loop.tick())
                else:
                    with trigger(), self.assertLogs(rf.logger, "ERROR"):
                        self.assertFalse(self.loop.tick())
                self.assertIsNotNone(self.sink.hand_output_stopped)
                self.assertFalse(self.sink.hand_send_enabled)

    def test_run_exit_on_external_stop_latches(self) -> None:
        self.build_real()
        stop = threading.Event()
        stop.set()  # a plain event (not HaltEvent): run() still latches on exit
        self.loop.run(stop, 15.0)
        self.assertEqual(self.sink.hand_output_stopped, "stop")


class RecoveryCandidateTest(Rig):
    """Counterexample 3 (Codex): a hand candidate taken while the feedback is invalid must not be
    sent when the feedback comes back without a new glove command. No stop latch is set here: the
    recovery path itself is under test."""

    def build_live(self) -> int:
        with mock.patch.object(rf, "ORCA_REAL_BLOCKED", False):
            self.build(orca_mode="real")
        self.run_ticks(0.3, hand=hand_with(self.cfg, index_mcp=20.0))
        self.assertEqual(self.orca.sent[-1]["index_mcp"], 20.0)
        return len(self.orca.sent)

    def assert_resumes_on_new_input(self, n0: int) -> None:
        self.assertIsNone(self.sink.hand_output_stopped)  # no latch: normal control continues
        self.run_ticks(DT, hand=hand_with(self.cfg, index_mcp=33.0))
        self.assertEqual(len(self.orca.sent), n0 + 1)
        self.assertEqual(self.orca.sent[-1]["index_mcp"], 33.0)

    def test_hand_feedback_recovery_does_not_send_the_cached_candidate(self) -> None:
        n0 = self.build_live()
        self.orca.deg["index_mcp"] = math.nan  # hand feedback missing
        self.actions.put(hand_with(self.cfg, index_mcp=27.0))  # candidate during the gap
        self.run_ticks(2 * DT)
        self.assertGreater(self.loop.counts["hand_feedback_missing"], 0)
        self.actions.put(hand_with(self.cfg, index_mcp=28.0))  # still queued at recovery
        self.orca.deg["index_mcp"] = 20.0  # feedback back, no new glove command
        self.run_ticks(0.3)  # within the 0.5 s glove hold of the cached candidate
        self.assertEqual(len(self.orca.sent), n0)
        self.assertEqual(self.loop.glove_state, "none")
        self.assert_resumes_on_new_input(n0)

    def test_arm_feedback_stale_recovery_does_not_send_the_cached_candidate(self) -> None:
        n0 = self.build_live()
        self.nero.stall = True
        self.run_ticks(0.3)  # past NERO_FEEDBACK_TIMEOUT: stale
        self.assertTrue(self.loop.feedback_stale)
        n_stale = len(self.orca.sent)
        self.actions.put(hand_with(self.cfg, index_mcp=27.0))
        self.run_ticks(2 * DT)
        self.actions.put(hand_with(self.cfg, index_mcp=28.0))
        self.nero.stall = False
        self.run_ticks(0.3)
        self.assertFalse(self.loop.feedback_stale)
        self.assertEqual(len(self.orca.sent), n_stale)
        self.assertEqual(self.loop.glove_state, "none")
        self.assert_resumes_on_new_input(n_stale)
        self.assertLessEqual(n_stale - n0, 4)  # only the live ticks before the feedback went stale


class LegacySinkBoundaryTest(unittest.TestCase):
    """CombinedNeroOrcaSink (teleop / mirror paths) with a FakeOrca in real mode, Nero sim."""

    def make(self, **kw):
        cfg = orca_config()
        self.orca = FakeOrca(cfg, neutral(cfg))
        sink = combined_sink.CombinedNeroOrcaSink(nero_output="sim", orca_output="real", orca_device=self.orca,
                                                  show_viewer=False, **kw)
        sink.connect()
        self.addCleanup(sink.close)
        self.cfg = cfg
        return sink

    def test_invalid_strict_feedback_latches(self) -> None:
        sink = self.make(strict_hand_feedback=True)
        h0 = len(self.orca.sent)  # connect's home send
        self.orca.deg["index_mcp"] = math.nan
        with self.assertLogs(combined_sink.logger, "ERROR"):
            sink.refresh()
        self.assertEqual(sink.hand_output_stopped, "hand feedback invalid")
        sink.dispatch_action(hand_with(self.cfg, index_mcp=30.0))
        self.assertEqual(len(self.orca.sent), h0)

    def test_run_loop_step_failure_latches(self) -> None:
        sink = self.make()
        h0 = len(self.orca.sent)
        q: queue.Queue = queue.Queue()
        with mock.patch.object(sink, "_advance", side_effect=RuntimeError("step")), \
                self.assertLogs(combined_sink.logger, "ERROR"):
            sink.run_loop(q, threading.Event())
        self.assertTrue(sink.hand_output_stopped.startswith("sink step failed"))
        self.assertEqual(len(self.orca.sent), h0 + 1)  # the failing step's send happened before the error
        sink.dispatch_action(hand_with(self.cfg, index_mcp=30.0))
        self.assertEqual(len(self.orca.sent), h0 + 1)


# ---------------------------------------------------------------- H3-HAND-PRECHECK-01-PARTIAL-01 (P1–P6)

FEETECH_SYNC_READ = 130


def core_on_servo(ser: ServoSerial) -> hardware.OrcaCoreHand:
    """``OrcaCoreHand`` with the real orca_core hand (repository config copy, calibrated) and the real
    Feetech client / packet handler on a fake port. Only the SDK's port opening is replaced; every
    non-read packet is refused at the port (a goal / torque packet would raise, nothing is written)."""
    from orca_core.hardware.feetech import sms_sts
    from orca_core.hardware.feetech_client import FeetechClient

    dev = hardware.OrcaCoreHand(hand_config_path())

    def connect():
        cfg = dev.config
        client = FeetechClient(cfg.motor_ids, cfg.port, cfg.baudrate)
        FeetechClient.OPEN_CLIENTS.discard(client)  # no atexit disconnect in tests
        hardware.lock_feetech_writes(client.port_handler)
        ph = client.port_handler
        ph.ser, ph.is_open, ph.tx_time_per_byte, ph.baudrate = ser, True, 1e-5, client.baudrate
        client.packet_handler = sms_sts(ph)
        client._connected = True
        dev._hand._motor_client = client
        return True, "fake servo port"

    dev._hand.connect = connect
    return dev


def drop_servo(dev: hardware.OrcaCoreHand) -> None:
    """Test cleanup only: close the fake port and detach the client (no SDK teardown I/O)."""
    client = dev._hand._motor_client
    if client is not None:
        client.port_handler.is_using = False
        client.port_handler.closePort()
        dev._hand._motor_client = None


def sdk_motor_ids_of(dev, joints) -> list[int]:
    return [m for m, j in dev.config.motor_to_joint_dict.items() if j in joints]


class StrictRealReadTest(unittest.TestCase):
    """P1 / P2 · F3: REAL readback through the strict reader (real SDK conversion and client)."""

    def make(self, ser: ServoSerial) -> hardware.OrcaCoreHand:
        dev = core_on_servo(ser)
        dev.connect()
        self.addCleanup(drop_servo, dev)
        return dev

    def test_p1_failed_motors_are_invalid_not_zero(self) -> None:
        ser = ServoSerial(silent={4, 13})
        dev = self.make(ser)
        # What the SDK's own read gives for the same port (before this fix: also the app's path via
        # the sync alias / its fallback): 0 for the failed motors → a finite joint angle.
        from orca_core.hardware.feetech_client import FeetechClient

        client = dev._hand._motor_client
        sdk_pos = FeetechClient.read_pos_vel_cur(client)[0]
        sdk_deg = dev._hand._motor_to_joint_pos(sdk_pos)
        failed = [dev.config.motor_to_joint_dict[m] for m in (4, 13)]
        self.assertEqual([sdk_pos[dev.config.motor_ids.index(m)] for m in (4, 13)], [0.0, 0.0])
        self.assertTrue(all(math.isfinite(sdk_deg[j]) for j in failed))  # the hazard: finite, wrong
        out = OrcaOutput("shadow", dev)
        deg, issues = out.read_sample()
        self.assertEqual(sorted(issues), sorted(failed))
        self.assertTrue(all(math.isnan(deg[j]) for j in failed))
        self.assertTrue(all(issues[j]["kind"] == "comm" for j in failed))
        self.assertTrue(all(math.isfinite(v) for j, v in deg.items() if j not in failed))
        self.assertEqual((out.deg.keys(), out.readback_issues.keys()), (deg.keys(), issues.keys()))  # one sample
        self.assertEqual({p[4] for p in ser.written}, {FEETECH_READ})  # reads only, no sync read

    def test_p1_all_motors_failed(self) -> None:
        ser = ServoSerial()
        dev = self.make(ser)
        ser.silent_all = True
        deg, issues = dev.read_sample()
        self.assertEqual(len(issues), len(dev.config.joint_ids))
        self.assertTrue(all(math.isnan(v) for v in deg.values()))

    def test_p1_valid_zero_degree_reading_is_kept(self) -> None:
        """A successful answer whose joint value is 0 deg (inside the ROM) is a valid reading. (No
        repository motor has raw 0 rad inside its calibrated range; see the fake-hand case for that.)"""
        probe = core_on_servo(ServoSerial())
        joint = next(j for j in probe.config.joint_ids
                     if probe.config.joint_roms_dict[j][0] + 1 < 0 < probe.config.joint_roms_dict[j][1] - 1)
        m = probe.config.joint_to_motor_map[joint]
        probe._hand._wrap_offsets_dict = {mm: 0.0 for mm in probe.config.motor_ids}
        rad = probe._hand._joint_to_motor_pos({joint: 0.0})[probe.config.motor_id_to_idx_dict[m]]
        ser = ServoSerial(raws={m: register(rad)})
        dev = self.make(ser)
        deg, issues = dev.read_sample()
        self.assertEqual(issues, {})
        self.assertAlmostEqual(deg[joint], 0.0, delta=0.2)  # one tick of quantization

    def test_p2_sync_read_never_recurses_and_failures_are_bounded(self) -> None:
        from orca_core.hardware.feetech_client import FeetechClient

        calls = []
        real_sync = FeetechClient.read_pos_vel_cur_sync

        def counting_sync(client, *a, **k):  # pre-fix: the app alias made its failure fallback itself
            calls.append(1)
            if len(calls) > 3:
                raise AssertionError(f"sync read re-entered {len(calls)} times (recursion)")
            return real_sync(client, *a, **k)

        ser = ServoSerial()
        with mock.patch.object(FeetechClient, "read_pos_vel_cur_sync", counting_sync):
            dev = self.make(ser)
            dev.read_sample()  # first reading also chooses the wrap offsets (one more READ round)
            n_motors = len(dev.config.motor_ids)
            ser.silent_all = True  # repeated failure
            for _ in range(2):
                w0 = len(ser.written)
                deg, issues = dev.read_sample()
                self.assertEqual(len(ser.written) - w0, n_motors)  # one READ per motor, no retry
                self.assertEqual(len(issues), n_motors)
            ser.silent_all = False  # recovery
            deg, issues = dev.read_sample()
        self.assertEqual(issues, {})
        self.assertTrue(all(math.isfinite(v) for v in deg.values()))
        self.assertEqual(calls, [])  # the sync read is not used at all
        self.assertNotIn(FEETECH_SYNC_READ, {p[4] for p in ser.written})


class StrictFeedbackLoopTest(Rig):
    """P1 / P2 at the control loop: the real SDK strict reading gates the arm (Orca shadow here; the
    hand command path is the existing gate). Invalid samples → no arm command; recovery → resumes."""

    def test_p1_p2_invalid_strict_samples_hold_then_resume(self) -> None:
        self.build()
        ser = ServoSerial()
        core = core_on_servo(ser)
        core.connect()
        self.addCleanup(drop_servo, core)
        self.sink._orca._device = core
        self.engage()
        self.run_ticks(0.6, d_base=(0, 0.05, 0))
        s0 = len(self.nero.sent)
        self.assertGreater(s0, 0)
        for silent, all_silent in (({4}, False), (set(), True), ({13}, False), ({13}, False)):
            ser.silent, ser.silent_all = silent, all_silent
            m0 = self.loop.counts["hand_feedback_missing"]
            self.run_ticks(2 * DT, d_base=(0, 0.10, -0.1))
            self.assertEqual(len(self.nero.sent), s0)  # no arm target on an invalid sample
            self.assertEqual(self.loop.counts["hand_feedback_missing"] - m0, 2)
            self.assertTrue(self.sink._orca.readback_issues)
        ser.silent, ser.silent_all = set(), False
        self.run_ticks(1.0, d_base=(0, 0.10, -0.1))
        self.assertGreater(len(self.nero.sent), s0)  # valid again: the existing gates resume control
        self.assertEqual(self.sink._orca.readback_issues, {})
        self.assertEqual({p[4] for p in ser.written}, {FEETECH_READ})


class FakeHandStrictReadTest(unittest.TestCase):
    """P1 on the fake SDK hand: a successful raw 0 register is a valid reading; a silent motor is not."""

    def test_p1_successful_raw_zero_vs_failed_motor(self) -> None:
        with mock.patch("orca_core.OrcaHand", FakeSdkHand):
            dev = hardware.OrcaCoreHand("unused.yaml")
        sdk = dev._hand
        dev.connect()
        m_zero, m_fail = sdk.config.motor_ids[0], sdk.config.motor_ids[1]
        sdk.raw_ticks[m_zero] = 0  # answered: 0 ticks = the calibrated lower limit (valid)
        sdk.silent = {m_fail}
        deg, issues = dev.read_sample()
        j_zero, j_fail = sdk.config.motor_to_joint_dict[m_zero], sdk.config.motor_to_joint_dict[m_fail]
        self.assertEqual(list(issues), [j_fail])
        self.assertEqual(deg[j_zero], sdk.config.joint_roms_dict[j_zero][0])
        self.assertTrue(math.isnan(deg[j_fail]))


class CloseStateTest(unittest.TestCase):
    """P3–P5 · C1–C3 on the fake SDK hand: the release owns the transport and the SDK I/O lock, keeps
    its failure state and reason, and a later close() repeats only the unconfirmed steps."""

    def make(self, block=False):
        with mock.patch("orca_core.OrcaHand", FakeSdkHand):
            dev = hardware.OrcaCoreHand("unused.yaml")
        sdk = dev._hand
        out = OrcaOutput("real", dev)
        out.connect()
        if block:
            out.block_sends("stop")
        connects = []
        real_connect = sdk.connect
        sdk.connect = lambda: (connects.append(1), real_connect())[1]
        self.connects = connects
        return out, dev, sdk

    def hold_read(self, out, sdk):
        """A reading parked inside the SDK motor lock (e.g. the viewer's idle refresh)."""
        entered, go = threading.Event(), threading.Event()
        sdk.in_read = lambda n: (entered.set(), go.wait(10.0))
        t = threading.Thread(target=out.refresh, daemon=True)
        t.start()
        self.assertTrue(entered.wait(5.0))
        return t, go

    def assert_no_motion_or_reconnect(self, sdk, writes) -> None:
        self.assertEqual(len(sdk.writes), writes)
        self.assertEqual(self.connects, [])

    def test_p3_close_while_a_read_holds_the_bus(self) -> None:
        out, dev, sdk = self.make()  # Baseline (not stopped): a released close would zero-move
        t, go = self.hold_read(out, sdk)
        w0 = len(sdk.writes)
        with mock.patch.object(hardware, "ORCA_CLOSE_WAIT_S", 0.2), self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "WAIT_TIMEOUT")
        self.assertIn("SDK read", out.close_incomplete)
        self.assertEqual(sdk.events, ["torque_on"])  # no torque off / disconnect under the read
        self.assertFalse(out.send(dict(sdk.pose, index_mcp=40.0)))  # new goal refused from close
        self.assert_no_motion_or_reconnect(sdk, w0)
        go.set()
        t.join(5.0)
        reads = sdk.bus_reads
        with self.assertRaises(RuntimeError):  # no new reading once close started
            out.refresh()
        self.assertEqual(sdk.bus_reads, reads)
        self.assertTrue(out.close())  # retry: no zero move (not the first close)
        self.assertEqual(sdk.events, ["torque_on", "torque_off", "torque_off", "disconnect"])
        self.assert_no_motion_or_reconnect(sdk, w0)
        self.assertIsNone(out.close_incomplete)
        self.assertEqual(out.release_state, "RELEASED")

    def test_p3_close_while_a_send_holds_the_device_lock(self) -> None:
        """Direct device close (no OrcaOutput send lock): a goal set in the transport keeps the device
        lock; close times out with nothing touched and the send's remaining waypoints are refused."""
        out, dev, sdk = self.make()
        entered, go = threading.Event(), threading.Event()
        sdk.in_transport = lambda n: (entered.set(), go.wait(10.0)) if n == 1 else None
        t = threading.Thread(target=lambda: self.assertRaises(hardware.OrcaSendBlocked, dev.send_deg,
                                                              dict(sdk.pose, index_mcp=50.0), 5), daemon=True)
        t.start()
        self.assertTrue(entered.wait(5.0))
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(dev.close(timeout=0.2))
        self.assertEqual(dev.release_state, "WAIT_TIMEOUT")
        self.assertEqual(sdk.events, ["torque_on", "transport_start"])
        go.set()
        t.join(5.0)
        self.assertEqual(len(sdk.writes), 1)  # the entered set only; waypoints 2..6 refused (closing)
        self.assertTrue(dev.close(timeout=1.0))
        self.assertEqual(sdk.events[-3:], ["torque_off", "torque_off", "disconnect"])
        self.assertEqual(len(sdk.writes), 1)  # no zero move on the retry

    def test_p5_sdk_failure_tuple_is_not_success_and_retry_repeats_only_disconnect(self) -> None:
        out, dev, sdk = self.make(block=True)
        sdk.disconnect_result = (False, "Disconnection failed: port busy")
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "CLEANUP_FAILED")
        self.assertIn("port busy", out.close_incomplete)
        self.assertIn("port_open=True", out.close_incomplete)
        self.assertIn("device state unknown", out.close_incomplete)
        self.assertEqual(sdk.events, ["torque_on", "torque_off", "torque_off", "disconnect"])
        sdk.disconnect_result = (True, "ok")
        self.assertTrue(out.close())
        # only the SDK disconnect is repeated (its own torque off inside), not the app's torque off
        self.assertEqual(sdk.events, ["torque_on", "torque_off", "torque_off", "disconnect", "torque_off",
                                      "disconnect"])
        self.assertIsNone(out.close_incomplete)
        self.assertTrue(out.close())  # released: nothing repeated
        self.assertEqual(len(sdk.events), 6)
        self.assert_no_motion_or_reconnect(sdk, 0)

    def test_p5_port_left_open_after_reported_success(self) -> None:
        out, dev, sdk = self.make(block=True)
        sdk.disconnect_leaves_port_open = True  # e.g. the client skipped closing a busy port
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "CLEANUP_FAILED")
        self.assertIn("(True, 'ok')", out.close_incomplete)
        self.assertIn("port_open=True", out.close_incomplete)

    def test_p5_torque_off_exception_then_busy_port_then_retry(self) -> None:
        out, dev, sdk = self.make()  # not stopped: the first close runs the Baseline zero move
        sdk.torque_raises = OSError("serial write failed")
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        n_zero = len(sdk.writes)
        self.assertEqual(n_zero, 26)  # first close only
        self.assertEqual(out.release_state, "CLEANUP_FAILED")
        self.assertIn("torque off raised", out.close_incomplete)
        self.assertNotIn("disconnect", sdk.events)  # disconnect not attempted after the failure
        first = out.close_incomplete
        sdk.torque_raises = None
        sdk._motor_client.port_handler.is_using = True  # stuck after the exception
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "BUS_BUSY")
        self.assertEqual(sdk.events.count("torque_off"), 1)  # no I/O while busy
        self.assertNotEqual(out.close_incomplete, first)  # latest reason kept, never cleared on failure
        sdk._motor_client.port_handler.is_using = False
        self.assertTrue(out.close())
        self.assertEqual(sdk.events[-3:], ["torque_off", "torque_off", "disconnect"])
        self.assert_no_motion_or_reconnect(sdk, n_zero)  # no zero move / goal on any retry
        self.assertIsNone(out.close_incomplete)

    def test_p5_disconnect_raises(self) -> None:
        out, dev, sdk = self.make(block=True)
        sdk.disconnect_raises = RuntimeError("driver bug")
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "CLEANUP_FAILED")
        self.assertIn("driver bug", out.close_incomplete)

    def test_p5_real_sdk_torque_off_failure_is_not_released(self) -> None:
        """Real orca_core disconnect on the fake port with writes refused: the SDK torque off raises
        inside disconnect, which returns (False, …); the busy flag stays set, so the retry does no I/O."""
        ser = ServoSerial()
        dev = core_on_servo(ser)
        dev.connect()
        self.addCleanup(drop_servo, dev)
        out = OrcaOutput("shadow", dev)  # never enabled: close goes straight to the SDK disconnect
        out.refresh()
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "CLEANUP_FAILED")
        self.assertIn("port_open=True", out.close_incomplete)
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "BUS_BUSY")
        self.assertEqual({p[4] for p in ser.written}, {FEETECH_READ})  # no torque / goal byte written


class SinkCloseRetryTest(unittest.TestCase):
    """P4 / P5 · C2 / C3 through the normal ``CombinedNeroOrcaSink.close()`` (teleop / real_follow)."""

    def make(self):
        with mock.patch("orca_core.OrcaHand", FakeSdkHand):
            dev = hardware.OrcaCoreHand("unused.yaml")
        sdk = dev._hand
        sink = combined_sink.CombinedNeroOrcaSink(nero_output="sim", orca_output="real", orca_device=dev,
                                                  show_viewer=False)
        sink.connect()
        if sink._renderer is not None:  # GL renderer: closed here on the main thread (a close from a
            sink._renderer.close()      # worker thread, as in the concurrent case, crashes the GL driver)
            sink._renderer = mock.Mock()
        self.closes = {"cameras": 0, "nero": 0}
        real_cam, real_nero = sink._cameras.close, sink._nero.close
        sink._cameras.close = lambda: (self.closes.__setitem__("cameras", self.closes["cameras"] + 1), real_cam())
        sink._nero.close = lambda: (self.closes.__setitem__("nero", self.closes["nero"] + 1), real_nero())
        return sink, sdk

    def tail(self, sdk) -> list[str]:
        return [e for e in sdk.events if e in ("torque_off", "disconnect")]

    def test_p4_timeout_then_normal_close_retries_only_the_orca(self) -> None:
        sink, sdk = self.make()
        entered, go = threading.Event(), threading.Event()
        sdk.in_read = lambda n: (entered.set(), go.wait(10.0))
        t = threading.Thread(target=sink._orca.refresh, daemon=True)
        t.start()
        self.assertTrue(entered.wait(5.0))
        w0 = len(sdk.writes)
        with mock.patch.object(hardware, "ORCA_CLOSE_WAIT_S", 0.2), self.assertLogs(hardware.logger, "ERROR"):
            sink.close()
        self.assertIn("SDK read", sink.hand_close_incomplete)
        self.assertEqual(self.tail(sdk), [])
        self.assertFalse(sink._orca.send(dict(sdk.pose, index_mcp=30.0)))  # no new hand goal after close
        go.set()
        t.join(5.0)
        sink.close()  # the caller closes again once the read returned
        self.assertIsNone(sink.hand_close_incomplete)
        self.assertEqual(self.tail(sdk), ["torque_off", "torque_off", "disconnect"])
        sink.close()
        self.assertEqual(self.tail(sdk), ["torque_off", "torque_off", "disconnect"])  # not repeated
        self.assertEqual(self.closes, {"cameras": 1, "nero": 1})
        self.assertEqual(len(sdk.writes), w0)  # no zero move on the retry, no goal

    def test_p4_concurrent_closes_have_one_owner(self) -> None:
        sink, sdk = self.make()
        barrier = threading.Barrier(2)
        ts = [threading.Thread(target=lambda: (barrier.wait(5.0), sink.close()), daemon=True) for _ in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(15.0)
        self.assertEqual(self.tail(sdk), ["torque_off", "torque_off", "disconnect"])
        self.assertEqual(self.closes, {"cameras": 1, "nero": 1})
        self.assertIsNone(sink.hand_close_incomplete)

    def test_p5_front_stage_exceptions_do_not_skip_the_orca(self) -> None:
        sink, sdk = self.make()
        sink._cameras.close = mock.Mock(side_effect=OSError("camera"))
        nero_close = sink._nero.close
        sink._nero.close = mock.Mock(side_effect=RuntimeError("nero"))
        with self.assertLogs(combined_sink.logger, "ERROR"):
            sink.close()
        self.assertEqual(self.tail(sdk), ["torque_off", "torque_off", "disconnect"])  # Orca released anyway
        self.assertIsNone(sink.hand_close_incomplete)
        sink._nero.close = nero_close
        sink.close()  # the failed Nero stage is retried; cameras (closed with an error) and Orca are not
        self.assertEqual(self.closes["nero"], 1)
        self.assertEqual(sink._cameras.close.call_count, 1)
        self.assertEqual(self.tail(sdk), ["torque_off", "torque_off", "disconnect"])

    def test_p5_orca_failure_kept_until_a_confirmed_release(self) -> None:
        sink, sdk = self.make()
        sink.stop_hand_output("stop")
        sdk.disconnect_result = (False, "Disconnection failed: x")
        with self.assertLogs(hardware.logger, "ERROR"):
            sink.close()
        self.assertIn("Disconnection failed", sink.hand_close_incomplete)
        with self.assertLogs(hardware.logger, "ERROR"):
            sink.close()  # still failing: reason kept
        self.assertIn("Disconnection failed", sink.hand_close_incomplete)
        sdk.disconnect_result = (True, "ok")
        sink.close()
        self.assertIsNone(sink.hand_close_incomplete)
        self.assertEqual(self.closes, {"cameras": 1, "nero": 1})



class CloseRetryCounterexampleTest(unittest.TestCase):
    """PARTIAL-01 independent review (Codex): two close counterexamples.

    A · the first close times out on the OUTER ``OrcaOutput._send_lock`` (a send in progress), so the
    device close is never reached; once the send returns, the normal ``sink.close()`` is called again.
    That retry must not run the Baseline zero move (or any goal / reconnect).
    B · the SDK disconnect closes the host port and its connected flag, then reports failure. A host
    port that is closed is not a confirmed SDK cleanup: the failure state and its first reason stay
    until an SDK cleanup is confirmed."""

    def make_sink(self):
        with mock.patch("orca_core.OrcaHand", FakeSdkHand):
            dev = hardware.OrcaCoreHand("unused.yaml")
        sdk = dev._hand
        sink = combined_sink.CombinedNeroOrcaSink(nero_output="sim", orca_output="real", orca_device=dev,
                                                  show_viewer=False)
        sink.connect()
        if sink._renderer is not None:
            sink._renderer.close()
            sink._renderer = mock.Mock()
        connects = []
        real_connect = sdk.connect
        sdk.connect = lambda: (connects.append(1), real_connect())[1]
        self.connects = connects
        return sink, sdk

    def cleanup_events(self, sdk) -> list[str]:
        return [e for e in sdk.events if e in ("torque_off", "disconnect")]

    def test_a_outer_send_lock_timeout_then_normal_sink_close_sends_nothing(self) -> None:
        sink, sdk = self.make_sink()
        entered, go = threading.Event(), threading.Event()
        sdk.in_transport = lambda n: (entered.set(), go.wait(10.0)) if n == 1 else None
        target = dict(sdk.pose, index_mcp=sdk.pose["index_mcp"] + 10.0)
        t = threading.Thread(target=lambda: sink._orca.send(target), daemon=True)
        t.start()
        self.assertTrue(entered.wait(5.0))  # the send holds OrcaOutput._send_lock (outer lock)
        with mock.patch.object(hardware, "ORCA_CLOSE_WAIT_S", 0.2), self.assertLogs(hardware.logger, "ERROR"):
            sink.close()
        first_reason = sink.hand_close_incomplete
        self.assertIn("send still in progress", first_reason)
        self.assertEqual(self.cleanup_events(sdk), [])
        go.set()  # the send in progress returns (its own goal set only)
        t.join(5.0)
        w0 = len(sdk.writes)
        self.assertEqual(w0, 1)
        sink.close()  # normal close again, the send lock is free now
        self.assertEqual(len(sdk.writes), w0)  # no zero move (26 sets before the fix), no goal
        self.assertEqual(sdk.events.count("transport_start"), 1)
        self.assertEqual(self.cleanup_events(sdk), ["torque_off", "torque_off", "disconnect"])
        self.assertEqual(self.connects, [])  # no reconnect
        self.assertIsNone(sink.hand_close_incomplete)  # released, confirmed by the SDK
        sink.close()  # nothing repeated
        self.assertEqual((len(sdk.writes), len(self.cleanup_events(sdk))), (w0, 3))

    def test_a_outer_timeout_first_reason_and_state_kept_until_release(self) -> None:
        with mock.patch("orca_core.OrcaHand", FakeSdkHand):
            dev = hardware.OrcaCoreHand("unused.yaml")
        sdk = dev._hand
        out = OrcaOutput("real", dev)
        out.connect()
        entered, go = threading.Event(), threading.Event()
        sdk.in_transport = lambda n: (entered.set(), go.wait(10.0))
        t = threading.Thread(target=lambda: out.send(dict(sdk.pose, index_mcp=30.0)), daemon=True)
        t.start()
        self.assertTrue(entered.wait(5.0))
        with mock.patch.object(hardware, "ORCA_CLOSE_WAIT_S", 0.2), self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "WAIT_TIMEOUT")
        first = out.close_incomplete
        go.set()
        t.join(5.0)
        sdk.disconnect_result = (False, "Disconnection failed: y")
        with self.assertLogs(hardware.logger, "ERROR"):
            self.assertFalse(out.close())
        self.assertEqual(out.release_state, "CLEANUP_FAILED")
        self.assertTrue(out.close_incomplete.startswith(first))  # the first reason is kept
        self.assertIn("Disconnection failed: y", out.close_incomplete)  # with the latest attempt
        self.assertEqual(len(sdk.writes), 1)  # no zero move on any retry

    def test_b_sdk_failure_after_host_port_closed_is_not_released(self) -> None:
        sink, sdk = self.make_sink()
        sink.stop_hand_output("stop")
        real_disconnect = sdk.disconnect

        def closes_then_fails():  # the SDK closed the host side, then reported a failure
            with sdk._motor_lock:
                sdk.disable_torque()
                sdk.log("disconnect")
                client = sdk._motor_client
                client.port_handler.is_open = False
                client.port_handler.ser.is_open = False
                client._connected = False
            return False, "SDK teardown failed after host port closure"

        sdk.disconnect = closes_then_fails
        with self.assertLogs(hardware.logger, "ERROR"):
            sink.close()
        first = sink.hand_close_incomplete
        self.assertIn("SDK teardown failed after host port closure", first)
        self.assertIn("port_open=False", first)
        self.assertEqual(sink._orca.release_state, "CLEANUP_FAILED")
        for _ in range(2):  # retries: host port closed, no SDK success confirmed
            with self.assertLogs(hardware.logger, "ERROR"):
                sink.close()
            self.assertEqual(sink._orca.release_state, "CLEANUP_FAILED")  # not RELEASED
            self.assertTrue(sink.hand_close_incomplete.startswith(first))  # first reason kept
        self.assertFalse(sink._orca.send(dict(sdk.pose, index_mcp=30.0)))
        self.assertEqual((sdk.writes, self.connects), ([], []))  # no goal, no reconnect
        sdk.disconnect = real_disconnect  # the SDK now confirms its cleanup
        sink.close()
        self.assertIsNone(sink.hand_close_incomplete)
        self.assertEqual(sink._orca.release_state, "RELEASED")
        self.assertEqual((sdk.writes, self.connects), ([], []))

if __name__ == "__main__":
    unittest.main()
