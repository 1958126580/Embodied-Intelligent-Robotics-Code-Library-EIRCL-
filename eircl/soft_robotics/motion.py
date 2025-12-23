"""
Biomimetic Motion Planner
=========================

Implements fluid, natural motion planning for humanoid robots
using soft robotic actuators.

Motion Planning Principles:
    - Minimum jerk trajectories for smooth motion
    - Biological motion patterns (CPG-based)
    - Coordinated multi-joint movement
    - Real-time adaptation to perturbations

Key Features:
    - Trajectory generation with biomimetic profiles
    - Central Pattern Generator (CPG) for rhythmic motion
    - Inverse kinematics for soft limbs
    - Motion blending for smooth transitions

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Chapter 10: Biomimetic Motion Control.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum


class MotionProfile(Enum):
    """Available motion trajectory profiles."""
    LINEAR = "linear"
    MINIMUM_JERK = "minimum_jerk"
    SINUSOIDAL = "sinusoidal"
    CUBIC_SPLINE = "cubic_spline"
    BIOLOGICAL = "biological"


@dataclass
class Waypoint:
    """
    A waypoint in a motion trajectory.

    Attributes:
        position: Joint positions or end-effector pose
        velocity: Desired velocity at waypoint
        time: Time to reach waypoint (relative)
        blend_radius: Radius for path blending
    """
    position: np.ndarray
    velocity: Optional[np.ndarray] = None
    time: float = 1.0
    blend_radius: float = 0.0


@dataclass
class TrajectorySegment:
    """
    A segment of a motion trajectory.

    Attributes:
        start: Starting waypoint
        end: Ending waypoint
        duration: Segment duration (s)
        profile: Motion profile type
    """
    start: Waypoint
    end: Waypoint
    duration: float
    profile: MotionProfile = MotionProfile.MINIMUM_JERK


class TrajectoryGenerator:
    """
    Generates smooth trajectories between waypoints.

    Supports various trajectory profiles including the
    minimum jerk profile for human-like motion.

    Minimum Jerk Profile:
        x(t) = x₀ + (xf - x₀)[10τ³ - 15τ⁴ + 6τ⁵]
        where τ = t/T is normalized time

    This profile minimizes the integral of jerk squared,
    resulting in smooth, natural-looking motion.

    Example:
        >>> gen = TrajectoryGenerator()
        >>> start = Waypoint(np.array([0, 0, 0]))
        >>> end = Waypoint(np.array([1, 1, 0]))
        >>> trajectory = gen.generate(start, end, duration=2.0)
        >>>
        >>> for t in np.linspace(0, 2, 100):
        ...     pos, vel, acc = trajectory(t)
    """

    def generate(
        self,
        start: Waypoint,
        end: Waypoint,
        duration: float,
        profile: MotionProfile = MotionProfile.MINIMUM_JERK
    ) -> Callable[[float], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Generate trajectory function.

        Args:
            start: Starting waypoint
            end: Ending waypoint
            duration: Trajectory duration (s)
            profile: Motion profile type

        Returns:
            Function that takes time and returns (position, velocity, acceleration)
        """
        if profile == MotionProfile.MINIMUM_JERK:
            return self._minimum_jerk_trajectory(start, end, duration)
        elif profile == MotionProfile.LINEAR:
            return self._linear_trajectory(start, end, duration)
        elif profile == MotionProfile.SINUSOIDAL:
            return self._sinusoidal_trajectory(start, end, duration)
        else:
            return self._minimum_jerk_trajectory(start, end, duration)

    def _minimum_jerk_trajectory(
        self,
        start: Waypoint,
        end: Waypoint,
        duration: float
    ) -> Callable:
        """Generate minimum jerk trajectory."""
        x0 = start.position.astype(np.float64)
        xf = end.position.astype(np.float64)
        T = duration

        v0 = start.velocity if start.velocity is not None else np.zeros_like(x0)
        vf = end.velocity if end.velocity is not None else np.zeros_like(xf)

        def trajectory(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            t = np.clip(t, 0, T)
            tau = t / T

            # Position: 5th order polynomial
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
            ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T
            dds = (60 * tau - 180 * tau**2 + 120 * tau**3) / T**2

            pos = x0 + (xf - x0) * s
            vel = (xf - x0) * ds
            acc = (xf - x0) * dds

            return pos, vel, acc

        return trajectory

    def _linear_trajectory(
        self,
        start: Waypoint,
        end: Waypoint,
        duration: float
    ) -> Callable:
        """Generate linear trajectory."""
        x0 = start.position.astype(np.float64)
        xf = end.position.astype(np.float64)
        T = duration

        def trajectory(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            t = np.clip(t, 0, T)
            tau = t / T

            pos = x0 + (xf - x0) * tau
            vel = (xf - x0) / T
            acc = np.zeros_like(x0)

            return pos, vel, acc

        return trajectory

    def _sinusoidal_trajectory(
        self,
        start: Waypoint,
        end: Waypoint,
        duration: float
    ) -> Callable:
        """Generate sinusoidal (smooth start/stop) trajectory."""
        x0 = start.position.astype(np.float64)
        xf = end.position.astype(np.float64)
        T = duration

        def trajectory(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            t = np.clip(t, 0, T)
            tau = t / T

            # Sinusoidal profile
            s = 0.5 * (1 - np.cos(np.pi * tau))
            ds = 0.5 * np.pi * np.sin(np.pi * tau) / T
            dds = 0.5 * np.pi**2 * np.cos(np.pi * tau) / T**2

            pos = x0 + (xf - x0) * s
            vel = (xf - x0) * ds
            acc = (xf - x0) * dds

            return pos, vel, acc

        return trajectory


@dataclass
class CPGConfig:
    """
    Configuration for Central Pattern Generator.

    Attributes:
        num_oscillators: Number of coupled oscillators
        natural_frequency: Natural frequency (Hz)
        coupling_strength: Coupling between oscillators
        adaptation_rate: Rate of frequency adaptation
    """
    num_oscillators: int = 4
    natural_frequency: float = 1.0
    coupling_strength: float = 2.0
    adaptation_rate: float = 0.5


class CentralPatternGenerator:
    """
    Central Pattern Generator for rhythmic motion.

    CPGs generate rhythmic patterns without sensory feedback,
    based on coupled nonlinear oscillators. They are found in
    biological systems for locomotion, breathing, etc.

    Model (Hopf oscillator):
        ẋ = α(μ - r²)x - ωy
        ẏ = α(μ - r²)y + ωx

    where r² = x² + y², μ controls amplitude, ω is frequency.

    Example:
        >>> config = CPGConfig(num_oscillators=4, natural_frequency=1.0)
        >>> cpg = CentralPatternGenerator(config)
        >>>
        >>> for _ in range(1000):
        ...     outputs = cpg.step(dt=0.01)
        ...     # Use outputs to drive joint oscillations
    """

    def __init__(self, config: Optional[CPGConfig] = None):
        """
        Initialize CPG.

        Args:
            config: CPG configuration
        """
        self.config = config or CPGConfig()
        n = self.config.num_oscillators

        # State: [x, y] for each oscillator
        self.state = np.zeros((n, 2))

        # Initialize with small perturbation
        self.state[:, 0] = 0.1 + 0.01 * np.random.randn(n)
        self.state[:, 1] = 0.01 * np.random.randn(n)

        # Parameters
        self.omega = np.ones(n) * 2 * np.pi * self.config.natural_frequency
        self.mu = np.ones(n)  # Amplitude
        self.alpha = 2.0  # Convergence rate

        # Coupling matrix (nearest neighbor)
        self.coupling = np.zeros((n, n))
        for i in range(n):
            if i > 0:
                self.coupling[i, i - 1] = self.config.coupling_strength
            if i < n - 1:
                self.coupling[i, i + 1] = self.config.coupling_strength

        # Phase differences (for gait patterns)
        self.phase_bias = np.linspace(0, 2 * np.pi, n, endpoint=False)

        self.time = 0.0

    def step(self, dt: float = 0.01) -> np.ndarray:
        """
        Advance CPG by one time step.

        Args:
            dt: Time step (s)

        Returns:
            Oscillator outputs (n,)
        """
        self.time += dt
        n = self.config.num_oscillators

        # Compute derivatives for each oscillator
        dstate = np.zeros_like(self.state)

        for i in range(n):
            x, y = self.state[i]
            r2 = x**2 + y**2

            # Hopf oscillator dynamics
            dx = self.alpha * (self.mu[i] - r2) * x - self.omega[i] * y
            dy = self.alpha * (self.mu[i] - r2) * y + self.omega[i] * x

            # Add coupling
            for j in range(n):
                if self.coupling[i, j] != 0:
                    xj, yj = self.state[j]
                    phase_diff = self.phase_bias[i] - self.phase_bias[j]

                    # Phase coupling
                    dx += self.coupling[i, j] * (
                        xj * np.cos(phase_diff) - yj * np.sin(phase_diff) - x
                    )
                    dy += self.coupling[i, j] * (
                        xj * np.sin(phase_diff) + yj * np.cos(phase_diff) - y
                    )

            dstate[i] = [dx, dy]

        # Euler integration
        self.state += dstate * dt

        # Output is first component (x) of each oscillator
        return self.state[:, 0].copy()

    def set_frequency(self, frequency: float) -> None:
        """Set oscillation frequency (Hz)."""
        self.omega = np.ones(self.config.num_oscillators) * 2 * np.pi * frequency

    def set_amplitude(self, amplitude: float) -> None:
        """Set oscillation amplitude."""
        self.mu = np.ones(self.config.num_oscillators) * amplitude**2

    def set_gait_pattern(self, pattern: str) -> None:
        """
        Set phase pattern for locomotion gait.

        Args:
            pattern: 'walk', 'trot', 'gallop', 'bound'
        """
        n = self.config.num_oscillators

        if pattern == "walk":
            # Sequential phases
            self.phase_bias = np.linspace(0, 2 * np.pi, n, endpoint=False)
        elif pattern == "trot":
            # Diagonal pairs in phase
            self.phase_bias = np.array([0, np.pi, np.pi, 0])[:n]
        elif pattern == "gallop":
            # Front/back separation
            self.phase_bias = np.array([0, 0, np.pi, np.pi])[:n]
        elif pattern == "bound":
            # All in phase
            self.phase_bias = np.zeros(n)

    def reset(self) -> None:
        """Reset to initial state."""
        n = self.config.num_oscillators
        self.state = np.zeros((n, 2))
        self.state[:, 0] = 0.1
        self.time = 0.0


@dataclass
class MotionPlannerConfig:
    """
    Configuration for biomimetic motion planner.

    Attributes:
        num_joints: Number of joints
        joint_limits: Joint position limits [(min, max), ...]
        velocity_limits: Maximum joint velocities
        trajectory_profile: Default trajectory profile
        cpg_enabled: Enable CPG for rhythmic motions
    """
    num_joints: int = 6
    joint_limits: Optional[List[Tuple[float, float]]] = None
    velocity_limits: Optional[np.ndarray] = None
    trajectory_profile: MotionProfile = MotionProfile.MINIMUM_JERK
    cpg_enabled: bool = True


class BiomimeticMotionPlanner:
    """
    Complete motion planner for biomimetic humanoid motion.

    Combines:
    - Trajectory generation (minimum jerk, etc.)
    - Central Pattern Generators for rhythmic motion
    - Motion blending for smooth transitions
    - Real-time replanning

    Example:
        >>> config = MotionPlannerConfig(num_joints=6)
        >>> planner = BiomimeticMotionPlanner(config)
        >>>
        >>> # Plan point-to-point motion
        >>> trajectory = planner.plan_motion(
        ...     current=np.zeros(6),
        ...     target=np.array([0.5, 0.3, 0.2, 0.1, 0, 0]),
        ...     duration=2.0
        ... )
        >>>
        >>> # Execute with soft robotics actuators
        >>> for t in np.linspace(0, 2, 200):
        ...     pos, vel, acc = planner.get_setpoint(t)
        ...     # Send to actuators

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 10.2: Motion Planning for Soft Robots.
    """

    def __init__(self, config: Optional[MotionPlannerConfig] = None):
        """
        Initialize motion planner.

        Args:
            config: Planner configuration
        """
        self.config = config or MotionPlannerConfig()
        self.trajectory_gen = TrajectoryGenerator()

        # CPG for rhythmic motion
        if self.config.cpg_enabled:
            self.cpg = CentralPatternGenerator(
                CPGConfig(num_oscillators=self.config.num_joints)
            )
        else:
            self.cpg = None

        # Current trajectory
        self._trajectory: Optional[Callable] = None
        self._trajectory_start_time = 0.0
        self._trajectory_duration = 0.0

        # Motion blending
        self._blend_trajectory: Optional[Callable] = None
        self._blend_factor = 0.0

        # State
        self.time = 0.0
        self._current_position = np.zeros(self.config.num_joints)
        self._current_velocity = np.zeros(self.config.num_joints)

    def plan_motion(
        self,
        current: np.ndarray,
        target: np.ndarray,
        duration: float,
        profile: Optional[MotionProfile] = None
    ) -> Callable:
        """
        Plan motion from current to target position.

        Args:
            current: Current joint positions
            target: Target joint positions
            duration: Motion duration (s)
            profile: Trajectory profile (uses default if None)

        Returns:
            Trajectory function
        """
        if profile is None:
            profile = self.config.trajectory_profile

        start = Waypoint(current)
        end = Waypoint(target)

        self._trajectory = self.trajectory_gen.generate(
            start, end, duration, profile
        )
        self._trajectory_start_time = self.time
        self._trajectory_duration = duration

        return self._trajectory

    def plan_via_waypoints(
        self,
        waypoints: List[Waypoint],
        durations: List[float]
    ) -> Callable:
        """
        Plan motion through multiple waypoints.

        Args:
            waypoints: List of waypoints
            durations: Duration for each segment

        Returns:
            Trajectory function
        """
        if len(waypoints) < 2:
            raise ValueError("Need at least 2 waypoints")

        if len(durations) != len(waypoints) - 1:
            raise ValueError("Need n-1 durations for n waypoints")

        # Generate segment trajectories
        segments: List[Tuple[Callable, float, float]] = []
        t_start = 0.0

        for i in range(len(waypoints) - 1):
            traj = self.trajectory_gen.generate(
                waypoints[i], waypoints[i + 1], durations[i]
            )
            segments.append((traj, t_start, durations[i]))
            t_start += durations[i]

        total_duration = sum(durations)

        def multi_segment_trajectory(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            t = np.clip(t, 0, total_duration)

            for traj, seg_start, seg_dur in segments:
                if t <= seg_start + seg_dur:
                    return traj(t - seg_start)

            # Past end, return final position
            return segments[-1][0](segments[-1][2])

        self._trajectory = multi_segment_trajectory
        self._trajectory_start_time = self.time
        self._trajectory_duration = total_duration

        return self._trajectory

    def get_setpoint(
        self,
        t: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get position/velocity/acceleration setpoint at time t.

        Args:
            t: Time (uses current time if None)

        Returns:
            Tuple of (position, velocity, acceleration)
        """
        if t is None:
            t = self.time - self._trajectory_start_time

        if self._trajectory is None:
            return (
                self._current_position,
                self._current_velocity,
                np.zeros(self.config.num_joints)
            )

        pos, vel, acc = self._trajectory(t)

        # Apply joint limits
        if self.config.joint_limits:
            for i, (lo, hi) in enumerate(self.config.joint_limits):
                pos[i] = np.clip(pos[i], lo, hi)

        # Apply velocity limits
        if self.config.velocity_limits is not None:
            vel = np.clip(vel, -self.config.velocity_limits, self.config.velocity_limits)

        self._current_position = pos
        self._current_velocity = vel

        return pos, vel, acc

    def get_cpg_output(self, dt: float = 0.01) -> np.ndarray:
        """
        Get CPG output for rhythmic motion.

        Args:
            dt: Time step

        Returns:
            CPG outputs for each joint
        """
        if self.cpg is None:
            return np.zeros(self.config.num_joints)

        return self.cpg.step(dt)

    def blend_trajectories(
        self,
        traj1: Callable,
        traj2: Callable,
        blend_duration: float
    ) -> Callable:
        """
        Blend two trajectories over a duration.

        Args:
            traj1: First trajectory
            traj2: Second trajectory
            blend_duration: Duration of blend

        Returns:
            Blended trajectory function
        """
        def blended(t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            pos1, vel1, acc1 = traj1(t)
            pos2, vel2, acc2 = traj2(t)

            if t <= 0:
                alpha = 0.0
            elif t >= blend_duration:
                alpha = 1.0
            else:
                # Smooth blend
                tau = t / blend_duration
                alpha = 10 * tau**3 - 15 * tau**4 + 6 * tau**5

            pos = (1 - alpha) * pos1 + alpha * pos2
            vel = (1 - alpha) * vel1 + alpha * vel2
            acc = (1 - alpha) * acc1 + alpha * acc2

            return pos, vel, acc

        return blended

    def update(self, dt: float = 0.01) -> Dict[str, Any]:
        """
        Update planner state.

        Args:
            dt: Time step

        Returns:
            Current state information
        """
        self.time += dt

        pos, vel, acc = self.get_setpoint()

        # Add CPG modulation if enabled
        if self.cpg is not None:
            cpg_out = self.cpg.step(dt)
            # Optionally blend CPG with trajectory
        else:
            cpg_out = np.zeros(self.config.num_joints)

        return {
            'time': self.time,
            'position': pos,
            'velocity': vel,
            'acceleration': acc,
            'cpg_output': cpg_out,
        }

    def is_motion_complete(self) -> bool:
        """Check if current motion is complete."""
        if self._trajectory is None:
            return True
        elapsed = self.time - self._trajectory_start_time
        return elapsed >= self._trajectory_duration

    def reset(self) -> None:
        """Reset planner state."""
        self._trajectory = None
        self._trajectory_start_time = 0.0
        self._trajectory_duration = 0.0
        self.time = 0.0
        self._current_position = np.zeros(self.config.num_joints)
        self._current_velocity = np.zeros(self.config.num_joints)
        if self.cpg is not None:
            self.cpg.reset()
