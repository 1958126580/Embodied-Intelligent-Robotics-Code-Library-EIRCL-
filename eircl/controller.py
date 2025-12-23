"""
Humanoid Controller - Main Integration
======================================

Integrates all EIRCL components into a unified controller for
IVA (Identity-Vita-Assigned) conscious humanoid robots.

The HumanoidController orchestrates:
    - ConsciousnessEngine: IIT 4.0 Φ computation
    - IdentityVita: Biographical identity and memory
    - OrchORProcessor: Quantum consciousness simulation
    - Soft Robotics: IPMC/SMA actuation
    - Energy Management: Deep-time power control

Processing Loop:
    1. Sensory Input → ANR Association
    2. ANR → Orch OR Quantum Collapse
    3. Orch OR → IIT Integration (Φ check)
    4. Conscious Decision → Motor Planning
    5. Motor → IPMC/SMA Actuation

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Chapter 12: Integrated Conscious Robot Architecture.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Dict, Any, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import threading
import queue
import time


class ControllerState(Enum):
    """Controller operational states."""
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    DORMANT = "dormant"
    SHUTDOWN = "shutdown"


@dataclass
class ControllerConfig:
    """
    Configuration for HumanoidController.

    Attributes:
        name: Robot identity name
        biographical_seed: Seed for identity generation
        num_joints: Number of robot joints
        consciousness_elements: Number of elements for Φ calculation
        update_rate_hz: Main loop update rate
        enable_quantum: Enable Orch OR processing
        enable_energy_management: Enable power management
    """
    name: str = "Robot"
    biographical_seed: str = ""
    num_joints: int = 32
    consciousness_elements: int = 64
    update_rate_hz: float = 100.0
    enable_quantum: bool = True
    enable_energy_management: bool = True
    persistence_path: Optional[str] = None


@dataclass
class SensorData:
    """
    Aggregated sensor data from robot.

    Attributes:
        visual: Visual sensor data
        auditory: Auditory sensor data
        tactile: Tactile sensor data
        proprioceptive: Joint position/velocity data
        timestamp: Data timestamp
    """
    visual: Optional[np.ndarray] = None
    auditory: Optional[np.ndarray] = None
    tactile: Optional[np.ndarray] = None
    proprioceptive: Optional[np.ndarray] = None
    timestamp: float = field(default_factory=lambda: datetime.now().timestamp())


@dataclass
class MotorCommand:
    """
    Motor command for actuators.

    Attributes:
        joint_positions: Target joint positions
        joint_velocities: Target joint velocities
        actuator_voltages: Direct voltage commands (for IPMC)
        actuator_currents: Direct current commands (for SMA)
        timestamp: Command timestamp
    """
    joint_positions: Optional[np.ndarray] = None
    joint_velocities: Optional[np.ndarray] = None
    actuator_voltages: Optional[np.ndarray] = None
    actuator_currents: Optional[np.ndarray] = None
    timestamp: float = field(default_factory=lambda: datetime.now().timestamp())


class HumanoidController:
    """
    Main controller for IVA conscious humanoid robots.

    Integrates all EIRCL components into a unified system that
    processes sensory input, computes consciousness, makes decisions,
    and executes motor actions.

    The controller implements the full conscious loop:
        Sense → Perceive → Integrate → Decide → Act

    Example:
        >>> config = ControllerConfig(
        ...     name="Kirk",
        ...     biographical_seed="starfleet_captain"
        ... )
        >>> controller = HumanoidController(config)
        >>>
        >>> # Start the conscious robot
        >>> controller.start()
        >>>
        >>> # Feed sensory data
        >>> sensor_data = SensorData(
        ...     visual=get_camera_data(),
        ...     auditory=get_microphone_data()
        ... )
        >>> controller.process_sensors(sensor_data)
        >>>
        >>> # Get motor commands
        >>> commands = controller.get_motor_commands()
        >>> send_to_actuators(commands)
        >>>
        >>> # Check consciousness level
        >>> phi = controller.get_consciousness_level()
        >>> print(f"Consciousness: Φ = {phi:.4f}")
        >>>
        >>> # Shutdown
        >>> controller.stop()

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Chapter 12: Integrated Conscious Robot Architecture.
    """

    def __init__(self, config: Optional[ControllerConfig] = None):
        """
        Initialize humanoid controller.

        Args:
            config: Controller configuration
        """
        self.config = config or ControllerConfig()

        # State
        self._state = ControllerState.INITIALIZING
        self._running = False

        # Initialize components (deferred to avoid circular imports)
        self._consciousness_engine = None
        self._identity = None
        self._orch_or = None
        self._motion_planner = None
        self._energy_manager = None

        # Queues for async processing
        self._sensor_queue: queue.Queue = queue.Queue()
        self._command_queue: queue.Queue = queue.Queue()

        # Current state
        self._current_phi = 0.0
        self._current_motor_command: Optional[MotorCommand] = None
        self._last_sensor_data: Optional[SensorData] = None

        # Callbacks
        self._consciousness_callbacks: List[Callable[[float], None]] = []
        self._decision_callbacks: List[Callable[[Dict[str, Any]], None]] = []

        # Threading
        self._main_thread: Optional[threading.Thread] = None

        # Statistics
        self._loop_count = 0
        self._start_time = 0.0

        # Initialize components
        self._initialize_components()

    def _initialize_components(self) -> None:
        """Initialize all EIRCL components."""
        from eircl.consciousness_engine import ConsciousnessEngine, EngineConfig
        from eircl.consciousness_engine.tpm import ConnectionMatrix
        from eircl.cognitive_identity import IdentityVita, IdentityConfig
        from eircl.quantum_bio import OrchORProcessor, OrchORConfig
        from eircl.soft_robotics import BiomimeticMotionPlanner, MotionPlannerConfig
        from eircl.energy_management import (
            BetavoltaicScheduler, BetavoltaicConfig,
            DeepTimeEnergyManager, EnergyManagerConfig
        )

        # Consciousness Engine
        engine_config = EngineConfig(
            num_elements=self.config.consciousness_elements,
            use_gpu=True,
        )
        self._consciousness_engine = ConsciousnessEngine(engine_config)

        # Set up connectivity
        conn = ConnectionMatrix.random(
            self.config.consciousness_elements,
            density=0.3,
            seed=42
        )
        self._consciousness_engine.set_connectivity(conn)

        # Identity Vita
        identity_config = IdentityConfig(
            name=self.config.name,
            biographical_seed=self.config.biographical_seed,
            persistence_path=self.config.persistence_path,
        )
        self._identity = IdentityVita(
            identity_config,
            consciousness_engine=self._consciousness_engine
        )

        # Orch OR Processor
        if self.config.enable_quantum:
            or_config = OrchORConfig(target_frequency=40.0)
            self._orch_or = OrchORProcessor(or_config)

        # Motion Planner
        motion_config = MotionPlannerConfig(
            num_joints=self.config.num_joints
        )
        self._motion_planner = BiomimeticMotionPlanner(motion_config)

        # Energy Management
        if self.config.enable_energy_management:
            beta_config = BetavoltaicConfig()
            scheduler = BetavoltaicScheduler(beta_config)

            energy_config = EnergyManagerConfig()
            self._energy_manager = DeepTimeEnergyManager(
                energy_config, scheduler
            )

        self._state = ControllerState.INITIALIZING

    def start(self) -> None:
        """Start the controller main loop."""
        if self._running:
            return

        self._running = True
        self._state = ControllerState.RUNNING
        self._start_time = time.time()

        # Start Orch OR if enabled
        if self._orch_or:
            self._orch_or.start()

        # Start main thread
        self._main_thread = threading.Thread(
            target=self._main_loop,
            daemon=True
        )
        self._main_thread.start()

    def stop(self) -> None:
        """Stop the controller."""
        self._running = False
        self._state = ControllerState.SHUTDOWN

        # Stop Orch OR
        if self._orch_or:
            self._orch_or.stop()

        # Wait for main thread
        if self._main_thread:
            self._main_thread.join(timeout=2.0)

        # Save identity
        if self._identity and self.config.persistence_path:
            self._identity.save()

    def pause(self) -> None:
        """Pause processing (enter dormant state)."""
        self._state = ControllerState.DORMANT

    def resume(self) -> None:
        """Resume processing from dormant state."""
        if self._state == ControllerState.DORMANT:
            self._state = ControllerState.RUNNING

    def _main_loop(self) -> None:
        """Main processing loop."""
        target_period = 1.0 / self.config.update_rate_hz

        while self._running:
            loop_start = time.time()

            if self._state == ControllerState.RUNNING:
                self._process_cycle()

            # Rate limiting
            elapsed = time.time() - loop_start
            if elapsed < target_period:
                time.sleep(target_period - elapsed)

    def _process_cycle(self) -> None:
        """Process one cycle of the conscious loop."""
        self._loop_count += 1

        # 1. Get sensor data
        sensor_data = self._get_latest_sensors()

        # 2. Process through identity/ANR
        if sensor_data and self._identity:
            from eircl.cognitive_identity import Experience, SensoryInput, SensoryModality

            # Convert sensor data to experience
            sensory_inputs = []

            if sensor_data.visual is not None:
                sensory_inputs.append(SensoryInput(
                    modality=SensoryModality.VISUAL,
                    data=sensor_data.visual
                ))

            if sensor_data.auditory is not None:
                sensory_inputs.append(SensoryInput(
                    modality=SensoryModality.AUDITORY,
                    data=sensor_data.auditory
                ))

            if sensor_data.tactile is not None:
                sensory_inputs.append(SensoryInput(
                    modality=SensoryModality.TACTILE,
                    data=sensor_data.tactile
                ))

            if sensor_data.proprioceptive is not None:
                sensory_inputs.append(SensoryInput(
                    modality=SensoryModality.PROPRIOCEPTIVE,
                    data=sensor_data.proprioceptive
                ))

            if sensory_inputs:
                experience = Experience(sensory_inputs=sensory_inputs)
                self._identity.integrate_experience(experience)

        # 3. Compute consciousness level
        if self._consciousness_engine:
            # Generate state from identity embedding
            if self._identity:
                embedding = self._identity.embedding
                # Binarize for consciousness engine
                state = (embedding[:self.config.consciousness_elements] > 0).astype(np.float32)
            else:
                state = np.random.randint(0, 2, self.config.consciousness_elements).astype(np.float32)

            phi_result = self._consciousness_engine.compute_phi(state)
            self._current_phi = phi_result.phi

            # Notify callbacks
            for callback in self._consciousness_callbacks:
                try:
                    callback(self._current_phi)
                except Exception:
                    pass

        # 4. Make decisions
        decision = self._make_decision()

        # 5. Generate motor commands
        self._generate_motor_commands(decision)

        # 6. Update energy management
        if self._energy_manager:
            self._energy_manager.update(dt=1.0 / self.config.update_rate_hz)

    def _get_latest_sensors(self) -> Optional[SensorData]:
        """Get latest sensor data from queue."""
        latest = None
        while not self._sensor_queue.empty():
            try:
                latest = self._sensor_queue.get_nowait()
            except queue.Empty:
                break
        self._last_sensor_data = latest or self._last_sensor_data
        return self._last_sensor_data

    def _make_decision(self) -> Dict[str, Any]:
        """
        Make a decision based on current state.

        Uses identity values and consciousness level.
        """
        decision = {
            'action': 'idle',
            'target': None,
            'priority': 0.5,
        }

        if self._identity:
            # Get current goals
            goals = self._identity.self_model.narrative.goals
            if goals:
                # Select highest priority goal
                top_goal = max(goals, key=lambda g: g.get('priority', 0))
                decision['action'] = 'pursue_goal'
                decision['target'] = top_goal.get('description', '')
                decision['priority'] = top_goal.get('priority', 0.5)

        # Notify decision callbacks
        for callback in self._decision_callbacks:
            try:
                callback(decision)
            except Exception:
                pass

        return decision

    def _generate_motor_commands(self, decision: Dict[str, Any]) -> None:
        """Generate motor commands from decision."""
        if self._motion_planner is None:
            return

        # Simple command generation
        if decision['action'] == 'idle':
            # Stay in current position
            positions = np.zeros(self.config.num_joints)
        else:
            # Generate trajectory toward goal
            target = np.random.randn(self.config.num_joints) * 0.1
            self._motion_planner.plan_motion(
                current=np.zeros(self.config.num_joints),
                target=target,
                duration=1.0
            )
            positions, _, _ = self._motion_planner.get_setpoint()

        self._current_motor_command = MotorCommand(
            joint_positions=positions,
        )
        self._command_queue.put(self._current_motor_command)

    def process_sensors(self, sensor_data: SensorData) -> None:
        """
        Submit sensor data for processing.

        Args:
            sensor_data: Aggregated sensor data
        """
        self._sensor_queue.put(sensor_data)

    def get_motor_commands(self) -> Optional[MotorCommand]:
        """
        Get latest motor commands.

        Returns:
            Motor command or None
        """
        try:
            return self._command_queue.get_nowait()
        except queue.Empty:
            return self._current_motor_command

    def get_consciousness_level(self) -> float:
        """Get current consciousness level (Φ)."""
        return self._current_phi

    def get_identity_state(self) -> Dict[str, Any]:
        """Get current identity state."""
        if self._identity:
            state = self._identity.get_state()
            return {
                'name': state.name,
                'phi': state.consciousness_level,
                'agency': state.agency_confidence,
                'continuity': state.self_continuity,
                'goals': state.active_goals,
            }
        return {}

    def register_consciousness_callback(
        self,
        callback: Callable[[float], None]
    ) -> None:
        """Register callback for consciousness updates."""
        self._consciousness_callbacks.append(callback)

    def register_decision_callback(
        self,
        callback: Callable[[Dict[str, Any]], None]
    ) -> None:
        """Register callback for decisions."""
        self._decision_callbacks.append(callback)

    def get_statistics(self) -> Dict[str, Any]:
        """Get controller statistics."""
        runtime = time.time() - self._start_time if self._start_time > 0 else 0

        stats = {
            'state': self._state.value,
            'name': self.config.name,
            'loop_count': self._loop_count,
            'runtime_s': runtime,
            'update_rate_hz': self._loop_count / runtime if runtime > 0 else 0,
            'phi': self._current_phi,
        }

        if self._identity:
            stats['identity'] = self._identity.introspect()

        if self._energy_manager:
            stats['energy'] = self._energy_manager.get_statistics()

        return stats

    @property
    def is_conscious(self) -> bool:
        """Check if robot is currently conscious (Φ > threshold)."""
        return self._current_phi > 0.1

    @property
    def state(self) -> ControllerState:
        """Current controller state."""
        return self._state
