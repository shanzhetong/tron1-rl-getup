"""Unit tests for GetupWheelfootController sensor-freshness safety watchdog and warm-up boundary.

Compatible with both ``python -m unittest`` (no pytest required) and ``pytest``.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

DEPLOYMENT_ROOT = Path(__file__).resolve().parent.parent
if str(DEPLOYMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOYMENT_ROOT))

import limxsdk.datatypes as datatypes
from controllers import GetupWheelfootController


class _FakeClock:
    def __init__(self, start=100.0):
        self.now = float(start)

    def __call__(self):
        return self.now

    def advance(self, dt):
        self.now += float(dt)


class _DummyRobot:
    def __init__(self):
        self.state_cb = None
        self.imu_cb = None
        self.joy_cb = None
        self.diag_cb = None
        self.published_cmds = []

    def subscribeRobotState(self, cb):
        self.state_cb = cb

    def subscribeImuData(self, cb):
        self.imu_cb = cb

    def subscribeSensorJoy(self, cb):
        self.joy_cb = cb

    def subscribeDiagnosticValue(self, cb):
        self.diag_cb = cb

    def publishRobotCmd(self, cmd):
        self.published_cmds.append(
            {
                "q": list(cmd.q),
                "dq": list(cmd.dq),
                "tau": list(cmd.tau),
                "Kp": list(cmd.Kp),
                "Kd": list(cmd.Kd),
            }
        )


def _make_state(q=None, dq=None):
    state = datatypes.RobotState()
    state.q = list(q) if q is not None else [0.0, -0.35, 0.75, 0.0, 0.0, 0.35, -0.75, 0.0]
    state.dq = list(dq) if dq is not None else [0.0] * 8
    state.tau = [0.0] * 8
    return state


def _make_imu(quat_wxyz=(0.7071068, 0.0, -0.7071068, 0.0), gyro=(0.0, 0.0, 0.0)):
    imu = datatypes.ImuData()
    imu.quat = list(quat_wxyz)
    imu.gyro = list(gyro)
    imu.acc = [0.0, 0.0, 9.81]
    return imu


def _build_controller(start_controller=False):
    clock = _FakeClock(start=100.0)
    robot = _DummyRobot()
    model_dir = str(DEPLOYMENT_ROOT / "controllers" / "model")
    ctrl = GetupWheelfootController(
        model_dir,
        robot,
        "WF_TRON1A",
        "getup_gym",
        start_controller=start_controller,
        clock=clock,
    )
    return ctrl, robot, clock


def _feed_both(ctrl):
    ctrl.robot_state_callback(_make_state())
    ctrl.imu_data_callback(_make_imu())


class TestGetupControllerSafety(unittest.TestCase):
    def _assert_passive_damping(self, cmd, leg_kd=2.5, wheel_kd=0.8):
        self.assertTrue(np.allclose(cmd["q"], [0.0] * 8))
        self.assertTrue(np.allclose(cmd["dq"], [0.0] * 8))
        self.assertTrue(np.allclose(cmd["tau"], [0.0] * 8))
        self.assertTrue(np.allclose(cmd["Kp"], [0.0] * 8))
        expected_kd = [leg_kd, leg_kd, leg_kd, wheel_kd, leg_kd, leg_kd, leg_kd, wheel_kd]
        self.assertTrue(np.allclose(cmd["Kd"], expected_kd))

    def test_normal_fresh_streams_infer_and_command_active_stiffness(self):
        ctrl, robot, clock = _build_controller(start_controller=False)
        _feed_both(ctrl)

        for _ in range(32 * 4):
            clock.advance(0.005)
            _feed_both(ctrl)
            self.assertTrue(ctrl.step_control_loop())
            self.assertFalse(ctrl.sensor_fault_latched)

        self.assertEqual(ctrl.policy_step_count, 32)
        latest = robot.published_cmds[-1]
        self.assertAlmostEqual(latest["Kp"][0], 42.0, places=5)
        self.assertAlmostEqual(latest["Kp"][3], 0.0, places=5)
        self.assertTrue(np.any(np.abs(ctrl.actions) > 1e-6))

    def test_robot_state_timeout_latches_passive_damping_and_stops_inference(self):
        ctrl, robot, clock = _build_controller(start_controller=False)
        _feed_both(ctrl)
        self.assertTrue(ctrl.step_control_loop())
        steps_before = ctrl.policy_step_count

        clock.advance(0.26)
        ctrl.imu_data_callback(_make_imu())
        self.assertFalse(ctrl.step_control_loop())
        self.assertTrue(ctrl.sensor_fault_latched)
        self.assertIn("robot_state", ctrl.sensor_fault_reason)
        self.assertEqual(ctrl.policy_step_count, steps_before)
        self._assert_passive_damping(robot.published_cmds[-1])

    def test_imu_timeout_latches_passive_damping_and_stops_inference(self):
        ctrl, robot, clock = _build_controller(start_controller=False)
        _feed_both(ctrl)
        self.assertTrue(ctrl.step_control_loop())
        steps_before = ctrl.policy_step_count

        clock.advance(0.26)
        ctrl.robot_state_callback(_make_state())
        self.assertFalse(ctrl.step_control_loop())
        self.assertTrue(ctrl.sensor_fault_latched)
        self.assertIn("imu_data", ctrl.sensor_fault_reason)
        self.assertEqual(ctrl.policy_step_count, steps_before)
        self._assert_passive_damping(robot.published_cmds[-1])

    def test_both_streams_timeout_latches_passive_damping(self):
        ctrl, robot, clock = _build_controller(start_controller=False)
        _feed_both(ctrl)
        self.assertTrue(ctrl.step_control_loop())

        clock.advance(0.30)
        self.assertFalse(ctrl.step_control_loop())
        self.assertTrue(ctrl.sensor_fault_latched)
        self.assertIn("robot_state", ctrl.sensor_fault_reason)
        self.assertIn("imu_data", ctrl.sensor_fault_reason)
        self._assert_passive_damping(robot.published_cmds[-1])

    def test_latched_fault_stays_safe_after_stream_resumes_until_explicit_reset(self):
        ctrl, robot, clock = _build_controller(start_controller=False)
        self.assertTrue(ctrl.require_restart_after_sensor_timeout)

        _feed_both(ctrl)
        for _ in range(35 * 4):
            clock.advance(0.005)
            _feed_both(ctrl)
            self.assertTrue(ctrl.step_control_loop())
        self.assertTrue(np.any(np.abs(ctrl.actions) > 1e-6))

        clock.advance(0.30)
        self.assertFalse(ctrl.step_control_loop())
        self.assertTrue(ctrl.sensor_fault_latched)
        steps_at_fault = ctrl.policy_step_count
        self._assert_passive_damping(robot.published_cmds[-1])

        # Resume both streams without explicit reset -> remains latched in passive damping
        for _ in range(10):
            clock.advance(0.005)
            _feed_both(ctrl)
            self.assertFalse(ctrl.step_control_loop())
            self.assertTrue(ctrl.sensor_fault_latched)
            self.assertEqual(ctrl.policy_step_count, steps_at_fault)
            self._assert_passive_damping(robot.published_cmds[-1])

        # Explicit reset restarts cleanly from warm-up step 0 with zero actions
        ctrl.reset_fault_and_policy_state()
        clock.advance(0.005)
        _feed_both(ctrl)
        self.assertTrue(ctrl.step_control_loop())
        self.assertFalse(ctrl.sensor_fault_latched)
        self.assertEqual(ctrl.policy_step_count, 1)
        self.assertTrue(np.allclose(ctrl.actions, 0.0))

    def test_warmup_boundary_matches_training_31_zero_steps_and_history_pattern(self):
        """Verify steps 0..30 apply zero actions, step 31 activates, and 5-slot history matches training."""
        ctrl, _, clock = _build_controller(start_controller=False)
        self.assertEqual(ctrl.warmup_policy_steps, 31)

        _feed_both(ctrl)
        for policy_idx in range(32):
            for _ in range(4):
                clock.advance(0.005)
                _feed_both(ctrl)
                self.assertTrue(ctrl.step_control_loop())
            if policy_idx <= 30:
                self.assertTrue(
                    np.allclose(ctrl.actions, 0.0),
                    f"Expected zero action at policy step {policy_idx}",
                )
            else:
                self.assertTrue(
                    np.any(np.abs(ctrl.actions) > 1e-6),
                    "Expected active policy action at step index 31",
                )

        # Verify 5-slot history pattern [o_{t-2}, o_{t-2}, o_{t-1}, o_{t-1}, o_t]
        ctrl.reset_fault_and_policy_state()
        obs_seq = [np.full(34, float(i + 1), dtype=np.float32) for i in range(3)]
        ctrl._append_history(obs_seq[0])
        ctrl._append_history(obs_seq[0])
        ctrl._append_history(obs_seq[1])
        ctrl._append_history(obs_seq[1])
        ctrl._append_history(obs_seq[2])
        slots = [ctrl.proprio_history_buffer[k * 34 : (k + 1) * 34] for k in range(5)]
        self.assertEqual([int(s[0]) for s in slots], [1, 1, 2, 2, 3])


if __name__ == "__main__":
    unittest.main()
