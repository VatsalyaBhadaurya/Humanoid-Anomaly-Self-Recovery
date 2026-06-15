"""Synthetic physical simulator for a semi-humanoid robot.

Produces a 100Hz "ground truth" multivariate time series covering:
  - a differential-drive base (left/right wheels)
  - a torso yaw joint
  - two 6-DOF arms (shoulder pitch/roll/yaw, elbow, wrist pitch/yaw), each
    joint reporting both joint-side state (pos/vel/torque/temp) and
    motor-side telemetry (motor_current)
  - a 2-DOF head (pan + tilt)
  - battery / BMS
  - torso IMU
  - heartbeat / safety / commanded-velocity signals

Per-scenario randomized parameters (±~15% of nominal) encode the
"healthy operating variability" required by the synthetic dataset design
(SYSTEM_BLUEPRINT.md §4.5) so the model learns a *distribution* of healthy
behavior, not one fixed trajectory.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

MODE_SEQUENCE_POOL = ["MANUAL_DRIVE", "AUTONOMOUS_NAV", "MANIPULATION", "CHARGING"]


def jitter(rng: np.random.Generator, nominal: float, frac: float = 0.15) -> float:
    """Per-scenario parameter randomization within +/-frac of nominal."""
    return nominal * (1.0 + rng.uniform(-frac, frac))


@dataclass
class ModeSegment:
    mode: str
    duration: float


class ModeScheduler:
    """Builds a randomized mode timeline for one scenario.

    Pattern: BOOT -> IDLE -> [random active modes, optionally interleaved
    with IDLE] -> IDLE -> BOOT (shutdown ramp-down).
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def build(self) -> List[ModeSegment]:
        segs: List[ModeSegment] = []
        segs.append(ModeSegment("BOOT", self.rng.uniform(2, 4)))
        segs.append(ModeSegment("IDLE", self.rng.uniform(5, 15)))

        n_active = int(self.rng.integers(2, 4))
        for _ in range(n_active):
            m = str(self.rng.choice(MODE_SEQUENCE_POOL))
            dur = {
                "MANUAL_DRIVE": self.rng.uniform(10, 60),
                "AUTONOMOUS_NAV": self.rng.uniform(20, 90),
                "MANIPULATION": self.rng.uniform(10, 40),
                "CHARGING": self.rng.uniform(20, 60),
            }[m]
            segs.append(ModeSegment(m, dur))
            if self.rng.random() < 0.5:
                segs.append(ModeSegment("IDLE", self.rng.uniform(3, 10)))

        segs.append(ModeSegment("IDLE", self.rng.uniform(5, 15)))
        segs.append(ModeSegment("BOOT", self.rng.uniform(2, 4)))  # shutdown ramp
        return segs


@dataclass
class WheelParams:
    gear_ratio: float
    lag_tau: float
    current_k_rpm: float
    current_k_accel: float
    idle_current_mA: float
    load_current_k: float
    thermal_tau: float
    thermal_gain: float
    noise_std_rpm: float
    noise_std_current: float


class WheelSim:
    def __init__(self, params: WheelParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self.rpm = 0.0
        self.temp = 25.0

    def step(self, dt: float, target_rpm: float, payload_mass: float) -> Tuple[float, float, float, float]:
        alpha = dt / self.p.lag_tau
        new_rpm = self.rpm + alpha * (target_rpm - self.rpm)
        accel = (new_rpm - self.rpm) / dt
        self.rpm = new_rpm

        current = (
            self.p.current_k_rpm * abs(self.rpm)
            + self.p.current_k_accel * abs(accel)
            + self.p.idle_current_mA
            + self.p.load_current_k * payload_mass
            + self.rng.normal(0, self.p.noise_std_current)
        )
        # thermal RC: temp relaxes toward ambient + gain*current^2
        ambient = 25.0
        self.temp += (dt / self.p.thermal_tau) * (
            ambient + self.p.thermal_gain * (current ** 2) * 1e-6 - self.temp
        )
        encoder_delta = self.rpm * self.p.gear_ratio * dt + self.rng.normal(0, self.p.noise_std_rpm * 0.05)
        rpm_out = self.rpm + self.rng.normal(0, self.p.noise_std_rpm)
        return rpm_out, current, self.temp, encoder_delta


@dataclass
class JointParams:
    lag_tau: float
    gravity_coeff: float
    friction_coeff: float
    torque_noise_std: float
    thermal_tau: float
    thermal_gain: float
    motor_current_k_torque: float
    motor_current_k_vel: float
    motor_idle_current_mA: float
    motor_noise_std_current: float


class JointSim:
    def __init__(self, params: JointParams, rng: np.random.Generator, init_pos: float = 0.0):
        self.p = params
        self.rng = rng
        self.pos = init_pos
        self.vel = 0.0
        self.temp = 25.0
        self.target = init_pos

    MAX_VEL_DEG_S = 180.0  # actuator slew-rate limit; clamps step-change spikes

    def step(self, dt: float, payload_mass: float = 0.0) -> Tuple[float, float, float, float, float]:
        alpha = dt / self.p.lag_tau
        new_pos = self.pos + alpha * (self.target - self.pos)
        vel = (new_pos - self.pos) / dt
        vel = max(-self.MAX_VEL_DEG_S, min(self.MAX_VEL_DEG_S, vel))
        new_pos = self.pos + vel * dt
        self.pos = new_pos
        self.vel = vel

        torque = (
            self.p.gravity_coeff * math.sin(math.radians(self.pos)) * (1.0 + 0.2 * payload_mass)
            + self.p.friction_coeff * self.vel
            + self.rng.normal(0, self.p.torque_noise_std)
        )
        ambient = 25.0
        self.temp += (dt / self.p.thermal_tau) * (ambient + self.p.thermal_gain * (torque ** 2) - self.temp)

        # motor-side current draw: proportional to load torque + slew speed,
        # plus a baseline idle draw for the driver electronics/holding torque.
        motor_current = (
            self.p.motor_current_k_torque * abs(torque)
            + self.p.motor_current_k_vel * abs(self.vel)
            + self.p.motor_idle_current_mA
            + self.rng.normal(0, self.p.motor_noise_std_current)
        )
        return self.pos, self.vel, torque, self.temp, motor_current


class RobotSimulator:
    """100Hz multivariate semi-humanoid robot simulator for one scenario."""

    DT = 0.01  # 100 Hz base simulation rate

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.segments = ModeScheduler(self.rng).build()

        # --- randomized per-scenario parameters (healthy-variability, BLUEPRINT §4.5) ---
        wheel_p = WheelParams(
            gear_ratio=jitter(self.rng, 20.0),
            lag_tau=jitter(self.rng, 0.25),
            current_k_rpm=jitter(self.rng, 4.0),
            current_k_accel=jitter(self.rng, 8.0),
            idle_current_mA=jitter(self.rng, 350.0),
            load_current_k=jitter(self.rng, 600.0),
            thermal_tau=jitter(self.rng, 30.0),
            thermal_gain=jitter(self.rng, 4.0),
            noise_std_rpm=jitter(self.rng, 5.0),
            noise_std_current=jitter(self.rng, 40.0),
        )
        self.wheel_left = WheelSim(wheel_p, self.rng)
        self.wheel_right = WheelSim(wheel_p, self.rng)

        def joint_params(gravity, friction, tau=0.4, motor_k_torque=200.0, motor_idle=300.0, motor_k_vel=2.0):
            return JointParams(
                lag_tau=jitter(self.rng, tau),
                gravity_coeff=jitter(self.rng, gravity),
                friction_coeff=jitter(self.rng, friction),
                torque_noise_std=jitter(self.rng, 0.05),
                thermal_tau=jitter(self.rng, 60.0),
                thermal_gain=jitter(self.rng, 0.6),
                motor_current_k_torque=jitter(self.rng, motor_k_torque),
                motor_current_k_vel=jitter(self.rng, motor_k_vel),
                motor_idle_current_mA=jitter(self.rng, motor_idle),
                motor_noise_std_current=jitter(self.rng, 30.0),
            )

        # NOTE: friction_coeff is deliberately small (viscous friction
        # torque = friction_coeff * vel_deg_per_s). With lag-based target
        # tracking, a target step-change produces a one-step velocity spike
        # of up to ~(target_delta / lag_tau); large friction coefficients
        # would translate that into unrealistic torque/current spikes at
        # every mode transition (e.g. entering MANIPULATION).
        #
        # Each arm has 6 DOF: shoulder_pitch/roll/yaw, elbow, wrist_pitch/yaw.
        self.joints: Dict[str, JointSim] = {
            "torso_yaw": JointSim(joint_params(2.0, 0.03, tau=0.5, motor_k_torque=200.0, motor_idle=300.0), self.rng),
            "arm_l_shoulder_pitch": JointSim(joint_params(8.0, 0.04, motor_k_torque=250.0, motor_idle=400.0), self.rng),
            "arm_l_shoulder_roll": JointSim(joint_params(6.0, 0.04, motor_k_torque=230.0, motor_idle=380.0), self.rng),
            "arm_l_shoulder_yaw": JointSim(joint_params(2.0, 0.03, motor_k_torque=200.0, motor_idle=300.0), self.rng),
            "arm_l_elbow": JointSim(joint_params(5.0, 0.03, motor_k_torque=220.0, motor_idle=350.0), self.rng, init_pos=-30.0),
            "arm_l_wrist_pitch": JointSim(joint_params(1.0, 0.02, motor_k_torque=150.0, motor_idle=150.0), self.rng),
            "arm_l_wrist_yaw": JointSim(joint_params(0.8, 0.02, motor_k_torque=150.0, motor_idle=150.0), self.rng),
            "arm_r_shoulder_pitch": JointSim(joint_params(8.0, 0.04, motor_k_torque=250.0, motor_idle=400.0), self.rng),
            "arm_r_shoulder_roll": JointSim(joint_params(6.0, 0.04, motor_k_torque=230.0, motor_idle=380.0), self.rng),
            "arm_r_shoulder_yaw": JointSim(joint_params(2.0, 0.03, motor_k_torque=200.0, motor_idle=300.0), self.rng),
            "arm_r_elbow": JointSim(joint_params(5.0, 0.03, motor_k_torque=220.0, motor_idle=350.0), self.rng, init_pos=-30.0),
            "arm_r_wrist_pitch": JointSim(joint_params(1.0, 0.02, motor_k_torque=150.0, motor_idle=150.0), self.rng),
            "arm_r_wrist_yaw": JointSim(joint_params(0.8, 0.02, motor_k_torque=150.0, motor_idle=150.0), self.rng),
            "head_pan": JointSim(joint_params(0.3, 0.015, tau=0.3, motor_k_torque=100.0, motor_idle=100.0), self.rng),
            "head_tilt": JointSim(joint_params(0.3, 0.015, tau=0.3, motor_k_torque=100.0, motor_idle=100.0), self.rng),
        }
        self.arm_joint_names = [
            f"arm_{side}_{suffix}"
            for side in ("l", "r")
            for suffix in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_pitch", "wrist_yaw")
        ]

        # battery
        self.pack_voltage_nominal = jitter(self.rng, 48000.0)  # mV
        self.pack_internal_r = jitter(self.rng, 0.08)  # ohm-equivalent on mV/mA scale
        self.base_draw_mA = jitter(self.rng, 1500.0)
        self.soc = jitter(self.rng, 95.0, frac=0.03)

        # state
        self.t = 0.0
        self.cmd_linear_vel = 0.0
        self.cmd_angular_vel = 0.0
        self.payload_mass = 0.0
        self._seg_idx = 0
        self._seg_t = 0.0
        self._next_cmd_resample = 0.0
        self._next_head_resample = 0.0
        self._manip_pick_done = False
        self._manip_place_done = False

    # ------------------------------------------------------------------
    @property
    def total_duration(self) -> float:
        return sum(s.duration for s in self.segments)

    @property
    def current_mode(self) -> str:
        return self.segments[self._seg_idx].mode

    def _advance_segment_if_needed(self):
        while self._seg_t >= self.segments[self._seg_idx].duration and self._seg_idx < len(self.segments) - 1:
            self._seg_t -= self.segments[self._seg_idx].duration
            self._seg_idx += 1
            # reset per-segment resample timers on mode change
            self._next_cmd_resample = 0.0

    def _update_cmd_targets(self):
        mode = self.current_mode
        if self._seg_t >= self._next_cmd_resample:
            self._next_cmd_resample = self._seg_t + self.rng.uniform(2.0, 6.0)
            if mode in ("MANUAL_DRIVE",):
                self._cmd_linear_target = self.rng.uniform(-800, 800)
                self._cmd_angular_target = self.rng.uniform(-4000, 4000)
            elif mode == "AUTONOMOUS_NAV":
                self._cmd_linear_target = self.rng.uniform(-500, 500)
                self._cmd_angular_target = self.rng.uniform(-1500, 1500)
            else:
                self._cmd_linear_target = 0.0
                self._cmd_angular_target = 0.0

        tau = 0.3
        alpha = self.DT / tau
        self.cmd_linear_vel += alpha * (getattr(self, "_cmd_linear_target", 0.0) - self.cmd_linear_vel)
        self.cmd_angular_vel += alpha * (getattr(self, "_cmd_angular_target", 0.0) - self.cmd_angular_vel)

    # MANIPULATION reach-pose ranges and neutral/idle targets, per arm-joint
    # suffix (mirrored for "l" and "r" sides).
    _MANIP_TARGET_RANGES = {
        "shoulder_pitch": (20.0, 110.0),
        "shoulder_roll": (-10.0, 40.0),
        "shoulder_yaw": (-30.0, 30.0),
        "elbow": (-110.0, -10.0),
        "wrist_pitch": (-45.0, 45.0),
        "wrist_yaw": (-45.0, 45.0),
    }
    _NEUTRAL_TARGETS = {
        "shoulder_pitch": 0.0,
        "shoulder_roll": 0.0,
        "shoulder_yaw": 0.0,
        "elbow": -30.0,
        "wrist_pitch": 0.0,
        "wrist_yaw": 0.0,
    }

    def _update_joint_targets(self):
        mode = self.current_mode
        torso = self.joints["torso_yaw"]
        head_pan = self.joints["head_pan"]
        head_tilt = self.joints["head_tilt"]

        if mode == "MANIPULATION":
            seg_dur = self.segments[self._seg_idx].duration
            frac = self._seg_t / max(seg_dur, 1e-6)
            if not self._manip_pick_done and frac > 0.3:
                self.payload_mass = self.rng.uniform(0.5, 3.0)
                self._manip_pick_done = True
            if not self._manip_place_done and frac > 0.75:
                self.payload_mass = 0.0
                self._manip_place_done = True

            if self._seg_t >= self._next_head_resample:
                self._next_head_resample = self._seg_t + self.rng.uniform(6.0, 12.0)
                for side in ("l", "r"):
                    for suffix, (lo, hi) in self._MANIP_TARGET_RANGES.items():
                        self.joints[f"arm_{side}_{suffix}"].target = self.rng.uniform(lo, hi)
                torso.target = self.rng.uniform(-10, 10)
                head_pan.target = self.joints["arm_l_shoulder_pitch"].target / 3.0
                head_tilt.target = -10.0
        else:
            self._manip_pick_done = False
            self._manip_place_done = False
            for side in ("l", "r"):
                for suffix, val in self._NEUTRAL_TARGETS.items():
                    self.joints[f"arm_{side}_{suffix}"].target = val
            torso.target = 0.0
            if mode in ("IDLE", "AUTONOMOUS_NAV", "MANUAL_DRIVE"):
                # slow idle head scan
                head_pan.target = 15.0 * math.sin(2 * math.pi * self.t / 20.0)
                head_tilt.target = 0.0
            else:
                head_pan.target = 0.0
                head_tilt.target = 0.0

    def _differential_drive_targets(self) -> Tuple[float, float]:
        # crude diff-drive kinematics: wheel rpm from linear/angular cmd
        wheel_radius_mm = 75.0
        track_width_mm = 420.0
        v = self.cmd_linear_vel  # mm/s
        w = math.radians(self.cmd_angular_vel / 1000.0)  # mdeg/s -> rad/s
        v_left = v - w * track_width_mm / 2.0
        v_right = v + w * track_width_mm / 2.0
        rpm_left = (v_left / (2 * math.pi * wheel_radius_mm)) * 60.0
        rpm_right = (v_right / (2 * math.pi * wheel_radius_mm)) * 60.0
        return rpm_left, rpm_right

    def step(self) -> dict:
        self._advance_segment_if_needed()
        mode = self.current_mode
        self._update_cmd_targets()
        self._update_joint_targets()

        target_rpm_l, target_rpm_r = self._differential_drive_targets()
        rpm_l, cur_l, temp_l, enc_l = self.wheel_left.step(self.DT, target_rpm_l, self.payload_mass)
        rpm_r, cur_r, temp_r, enc_r = self.wheel_right.step(self.DT, target_rpm_r, self.payload_mass)

        joint_out = {}
        for name, joint in self.joints.items():
            pos, vel, torque, temp, motor_current = joint.step(self.DT, self.payload_mass)
            joint_out[name] = (pos, vel, torque, temp, motor_current)

        # battery
        joint_current_total = sum(abs(mc) for (_, _, _, _, mc) in joint_out.values())
        pack_current = abs(cur_l) + abs(cur_r) + joint_current_total + self.base_draw_mA
        if mode == "CHARGING":
            pack_current = -abs(jitter(self.rng, 8000.0, frac=0.2))
            self.soc = min(100.0, self.soc + self.DT * 0.05)
        else:
            self.soc = max(0.0, self.soc - self.DT * (pack_current / 1.0e6))
        pack_voltage = self.pack_voltage_nominal - self.pack_internal_r * pack_current + self.rng.normal(0, 20)
        bms_temp = 25.0 + 0.0008 * abs(pack_current) + self.rng.normal(0, 0.3)

        # IMU (derived from base motion)
        accel_x = (rpm_l + rpm_r) * 0.5 * 0.3 + self.rng.normal(0, 15)
        accel_y = (rpm_r - rpm_l) * 0.2 + self.rng.normal(0, 15)
        gyro_z = self.cmd_angular_vel * 0.9 + self.rng.normal(0, 50)

        out = {
            "t": self.t,
            "robot_mode": mode,
            "cmd_mode": mode,
            "cmd_linear_vel": self.cmd_linear_vel,
            "cmd_angular_vel": self.cmd_angular_vel,
            "base_left_rpm": rpm_l,
            "base_left_current": cur_l,
            "base_left_temp": temp_l,
            "base_left_encoder_delta": enc_l,
            "base_right_rpm": rpm_r,
            "base_right_current": cur_r,
            "base_right_temp": temp_r,
            "base_right_encoder_delta": enc_r,
            "pack_voltage": pack_voltage,
            "pack_current": pack_current,
            "soc": self.soc,
            "bms_temp": bms_temp,
            "accel_x": accel_x,
            "accel_y": accel_y,
            "gyro_z": gyro_z,
            "estop_active": 0,
            "safety_fault_code": 0,
            "status_flags": 1 if mode == "CHARGING" else 0,
        }
        for name, (pos, vel, torque, temp, motor_current) in joint_out.items():
            out[f"{name}_pos"] = pos
            out[f"{name}_vel"] = vel
            out[f"{name}_torque"] = torque
            out[f"{name}_temp"] = temp
            if name in self.arm_joint_names:
                out[f"{name}_motor_current"] = motor_current

        self.t += self.DT
        self._seg_t += self.DT
        return out

    def run(self) -> List[dict]:
        n_steps = int(round(self.total_duration / self.DT))
        return [self.step() for _ in range(n_steps)]
