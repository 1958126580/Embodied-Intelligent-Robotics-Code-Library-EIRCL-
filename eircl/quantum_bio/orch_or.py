"""
Orchestrated Objective Reduction (Orch OR) Processor
=====================================================

Implements the Orch OR model of consciousness where quantum computations
in microtubules orchestrate moments of conscious awareness.

Core Concepts:
    - Orchestration: Biological processes that prepare and maintain
      quantum superpositions in microtubules
    - Objective Reduction: Gravity-induced collapse of superpositions
      at the Penrose threshold E = ℏ/t
    - Conscious Moments: Each OR event corresponds to a discrete
      moment of conscious experience

The Orch OR model proposes:
    1. Tubulins in microtubules exist in quantum superposition
    2. Superpositions are orchestrated by biological processes
    3. Collapse occurs via objective reduction (gravity-induced)
    4. Each collapse corresponds to a conscious moment
    5. Consciousness frequency ~40 Hz (gamma oscillations)

Reference:
    Penrose, R., & Hameroff, S. (2014). Consciousness in the universe.
    Physics of Life Reviews, 11(1), 39-78.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Tuple, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import threading
import queue

from eircl.quantum_bio.microtubule import (
    MicrotubuleSimulator,
    MicrotubuleConfig,
    TubulinState,
    HBAR,
)


class ConsciousMomentType(Enum):
    """Types of conscious moments based on OR characteristics."""
    PERCEPTION = "perception"      # Sensory input processing
    COGNITION = "cognition"        # Abstract thought
    VOLITION = "volition"          # Decision/action selection
    EMOTION = "emotion"            # Emotional experience
    MEMORY = "memory"              # Memory retrieval
    SELF_REFLECTION = "self"       # Self-awareness


@dataclass
class ConsciousMoment:
    """
    A discrete moment of consciousness from an OR event.

    Each OR event produces a conscious moment with:
    - Qualia: The subjective experience content
    - Duration: Collapse time scale
    - Intensity: Related to number of involved tubulins
    - Content: Information from the collapsed state

    Attributes:
        timestamp: When the moment occurred
        moment_type: Classification of conscious content
        intensity: Strength of conscious experience
        duration: Time scale of the moment (s)
        content: Encoded conscious content
        tubulin_pattern: Pattern of collapsed states
        gravitational_energy: Energy at collapse
        integrated_info: Link to Φ if computed
    """
    timestamp: float
    moment_type: ConsciousMomentType
    intensity: float
    duration: float
    content: np.ndarray
    tubulin_pattern: List[int]
    gravitational_energy: float
    integrated_info: float = 0.0

    def __post_init__(self):
        if self.intensity < 0 or self.intensity > 1:
            self.intensity = np.clip(self.intensity, 0, 1)


@dataclass
class OrchestrationState:
    """
    State of the orchestration process.

    Orchestration maintains quantum coherence through:
    - Anesthesia-sensitive protein conformations
    - MAPs (Microtubule-Associated Proteins)
    - Actin gel-sol transitions
    - Gap junction coupling between neurons
    """
    coherence_level: float = 1.0
    orchestration_active: bool = True
    anesthesia_level: float = 0.0
    gap_junction_coupling: float = 1.0
    actin_state: str = "gel"  # "gel" or "sol"

    def modulate_coherence(self, factor: float) -> None:
        """Modulate coherence by factor."""
        self.coherence_level *= factor
        self.coherence_level = np.clip(self.coherence_level, 0, 1)


@dataclass
class OrchORConfig:
    """
    Configuration for Orch OR processor.

    Attributes:
        microtubule_config: Configuration for microtubule simulation
        target_frequency: Target conscious moment frequency (Hz)
        min_tubulins_for_consciousness: Minimum tubulins for OR
        moment_duration_range: Range of moment durations (s)
        orchestration_strength: Strength of biological orchestration
        consciousness_threshold: Φ threshold for consciousness
    """
    microtubule_config: Optional[MicrotubuleConfig] = None
    target_frequency: float = 40.0  # Gamma band
    min_tubulins_for_consciousness: int = 100
    moment_duration_range: Tuple[float, float] = (5e-3, 50e-3)
    orchestration_strength: float = 1.0
    consciousness_threshold: float = 0.1


class OrchORProcessor:
    """
    Main processor for Orchestrated Objective Reduction.

    Manages the orchestration of quantum superpositions in
    microtubules and triggers objective reduction events
    that correspond to moments of consciousness.

    The processor:
    1. Maintains quantum coherence through orchestration
    2. Monitors gravitational self-energy accumulation
    3. Triggers OR events at Penrose threshold
    4. Generates conscious moments from collapse patterns

    Example:
        >>> config = OrchORConfig(target_frequency=40.0)
        >>> processor = OrchORProcessor(config)
        >>>
        >>> # Start continuous processing
        >>> processor.start()
        >>>
        >>> # Process sensory input
        >>> input_pattern = encode_sensory_data(visual_input)
        >>> processor.inject_input(input_pattern)
        >>>
        >>> # Get conscious moments
        >>> moments = processor.get_recent_moments()
        >>> for m in moments:
        ...     print(f"Moment: {m.moment_type.value}, intensity: {m.intensity:.2f}")
        >>>
        >>> processor.stop()

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 6.3: Implementing Orch OR in Robotic Systems.
    """

    def __init__(
        self,
        config: Optional[OrchORConfig] = None,
        consciousness_callback: Optional[Callable[[ConsciousMoment], None]] = None
    ):
        """
        Initialize Orch OR processor.

        Args:
            config: Processor configuration
            consciousness_callback: Called when conscious moment occurs
        """
        self.config = config or OrchORConfig()

        # Initialize microtubule simulator
        mt_config = self.config.microtubule_config or MicrotubuleConfig()
        self.microtubule = MicrotubuleSimulator(mt_config)

        # Orchestration state
        self.orchestration = OrchestrationState()

        # Consciousness callback
        self._callback = consciousness_callback

        # Moment history
        self._moments: List[ConsciousMoment] = []
        self._moment_rate = 0.0

        # Processing state
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._input_queue: queue.Queue = queue.Queue()

        # Statistics
        self._total_or_events = 0
        self._total_conscious_moments = 0

    def start(self) -> None:
        """Start continuous Orch OR processing."""
        if self._running:
            return

        self._running = True

        # Initialize superposition
        self.microtubule.initialize_superposition(fraction=0.8)

        # Start processing thread
        self._thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop processing."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _processing_loop(self) -> None:
        """Main processing loop."""
        target_period = 1.0 / self.config.target_frequency
        dt = target_period / 100  # 100 steps per target period

        last_moment_time = 0.0

        while self._running:
            # Process any pending inputs
            self._process_inputs()

            # Step microtubule simulation
            result = self.microtubule.step(dt)

            # Apply orchestration
            self._apply_orchestration(dt)

            # Check for OR threshold
            if self.microtubule.check_or_threshold():
                or_result = self.microtubule.trigger_objective_reduction()
                self._total_or_events += 1

                # Generate conscious moment if sufficient tubulins
                if or_result['collapsed_count'] >= self.config.min_tubulins_for_consciousness:
                    moment = self._generate_conscious_moment(or_result)
                    self._moments.append(moment)
                    self._total_conscious_moments += 1

                    if self._callback:
                        self._callback(moment)

                # Update moment rate
                current_time = self.microtubule.time
                if last_moment_time > 0:
                    interval = current_time - last_moment_time
                    self._moment_rate = 1.0 / interval if interval > 0 else 0
                last_moment_time = current_time

                # Re-initialize superposition for next cycle
                self.microtubule.initialize_superposition(fraction=0.6)

    def _process_inputs(self) -> None:
        """Process pending input patterns."""
        while not self._input_queue.empty():
            try:
                input_pattern = self._input_queue.get_nowait()
                self._inject_pattern(input_pattern)
            except queue.Empty:
                break

    def _inject_pattern(self, pattern: np.ndarray) -> None:
        """
        Inject input pattern into microtubule states.

        Modulates tubulin superpositions based on input.
        """
        n = min(len(pattern), len(self.microtubule.tubulins))

        for i in range(n):
            if abs(pattern[i]) > 0.1:
                # Modulate phase based on input
                phase = pattern[i] * np.pi
                self.microtubule.tubulins[i].apply_phase(phase)

    def _apply_orchestration(self, dt: float) -> None:
        """
        Apply biological orchestration effects.

        Orchestration maintains quantum coherence through:
        - Protein conformational changes
        - Cytoskeletal dynamics
        - Gap junction synchronization
        """
        if not self.orchestration.orchestration_active:
            return

        # Coherence enhancement
        enhancement = self.config.orchestration_strength * dt

        # Anesthesia effect (disrupts orchestration)
        anesthesia_factor = 1.0 - self.orchestration.anesthesia_level

        # Effective orchestration
        effective = enhancement * anesthesia_factor * self.orchestration.gap_junction_coupling

        # Apply to coherence (reduce decoherence)
        self.orchestration.coherence_level += effective * (1 - self.orchestration.coherence_level)
        self.orchestration.coherence_level = min(1.0, self.orchestration.coherence_level)

    def _generate_conscious_moment(
        self,
        or_result: Dict[str, Any]
    ) -> ConsciousMoment:
        """
        Generate a conscious moment from OR event.

        Args:
            or_result: Result from objective reduction

        Returns:
            ConsciousMoment instance
        """
        # Extract pattern from collapsed states
        pattern = [s['state'] for s in or_result['states']]

        # Compute content vector
        n = len(pattern)
        content = np.zeros(256)  # Fixed dimension for content
        for i, state in enumerate(pattern[:256]):
            content[i] = float(state) * 2 - 1  # Map to [-1, 1]

        # Classify moment type based on pattern statistics
        moment_type = self._classify_moment(pattern)

        # Compute intensity
        intensity = or_result['collapsed_count'] / self.config.min_tubulins_for_consciousness
        intensity = min(1.0, intensity)

        # Compute duration from gravitational energy
        E = or_result['gravitational_energy']
        if E > 0:
            duration = HBAR / E
        else:
            duration = self.config.moment_duration_range[1]

        duration = np.clip(
            duration,
            self.config.moment_duration_range[0],
            self.config.moment_duration_range[1]
        )

        return ConsciousMoment(
            timestamp=or_result['time'],
            moment_type=moment_type,
            intensity=intensity,
            duration=duration,
            content=content,
            tubulin_pattern=pattern,
            gravitational_energy=E,
        )

    def _classify_moment(self, pattern: List[int]) -> ConsciousMomentType:
        """Classify moment type from collapse pattern."""
        if not pattern:
            return ConsciousMomentType.COGNITION

        # Statistical features of pattern
        mean_state = np.mean(pattern)
        variance = np.var(pattern)

        # Simple classification based on statistics
        if variance < 0.1:
            # Uniform pattern suggests perception
            return ConsciousMomentType.PERCEPTION
        elif mean_state > 0.7:
            # High activation suggests volition
            return ConsciousMomentType.VOLITION
        elif mean_state < 0.3:
            # Low activation suggests memory
            return ConsciousMomentType.MEMORY
        else:
            return ConsciousMomentType.COGNITION

    def inject_input(self, pattern: np.ndarray) -> None:
        """
        Inject sensory/cognitive input pattern.

        Args:
            pattern: Input pattern array
        """
        self._input_queue.put(pattern)

    def get_recent_moments(self, n: int = 10) -> List[ConsciousMoment]:
        """
        Get recent conscious moments.

        Args:
            n: Number of moments to return

        Returns:
            List of recent moments
        """
        return self._moments[-n:]

    def get_moment_frequency(self) -> float:
        """Get current conscious moment frequency (Hz)."""
        return self._moment_rate

    def set_anesthesia_level(self, level: float) -> None:
        """
        Set anesthesia level (disrupts consciousness).

        Args:
            level: Anesthesia level [0, 1]
        """
        self.orchestration.anesthesia_level = np.clip(level, 0, 1)

    def get_statistics(self) -> Dict[str, Any]:
        """Get processor statistics."""
        return {
            'total_or_events': self._total_or_events,
            'total_conscious_moments': self._total_conscious_moments,
            'moment_rate_hz': self._moment_rate,
            'orchestration': {
                'coherence_level': self.orchestration.coherence_level,
                'active': self.orchestration.orchestration_active,
                'anesthesia_level': self.orchestration.anesthesia_level,
            },
            'microtubule': self.microtubule.get_state_distribution(),
        }


class ObjectiveReductionEngine:
    """
    Engine for managing objective reduction events in robotic consciousness.

    Provides high-level interface for:
    - Triggering OR events based on cognitive load
    - Managing multiple OR processors
    - Integrating with consciousness engine (IIT)
    - Coordinating conscious moments across systems

    Example:
        >>> engine = ObjectiveReductionEngine(num_processors=4)
        >>> engine.set_consciousness_engine(consciousness_engine)
        >>>
        >>> # Process cognitive task
        >>> result = engine.process_cognitive_task(task_input)
        >>> if result.conscious:
        ...     print(f"Conscious processing: Φ={result.phi:.3f}")

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 6.4: OR Engine Architecture.
    """

    def __init__(
        self,
        num_processors: int = 1,
        config: Optional[OrchORConfig] = None
    ):
        """
        Initialize OR engine.

        Args:
            num_processors: Number of parallel OR processors
            config: Configuration for processors
        """
        self.config = config or OrchORConfig()
        self.num_processors = num_processors

        # Create processors
        self.processors: List[OrchORProcessor] = []
        for _ in range(num_processors):
            self.processors.append(OrchORProcessor(config=self.config))

        # Consciousness engine reference
        self._consciousness_engine = None

        # Moment aggregation
        self._all_moments: List[ConsciousMoment] = []

        # Running state
        self._running = False

    def set_consciousness_engine(self, engine: Any) -> None:
        """Set reference to IIT consciousness engine."""
        self._consciousness_engine = engine

    def start(self) -> None:
        """Start all processors."""
        self._running = True
        for processor in self.processors:
            processor.start()

    def stop(self) -> None:
        """Stop all processors."""
        self._running = False
        for processor in self.processors:
            processor.stop()

    def process_input(
        self,
        input_pattern: np.ndarray,
        processor_idx: int = 0
    ) -> None:
        """
        Process input through specified processor.

        Args:
            input_pattern: Input to process
            processor_idx: Which processor to use
        """
        if 0 <= processor_idx < len(self.processors):
            self.processors[processor_idx].inject_input(input_pattern)

    def get_conscious_moments(self) -> List[ConsciousMoment]:
        """Get all conscious moments from all processors."""
        moments = []
        for processor in self.processors:
            moments.extend(processor.get_recent_moments())

        # Sort by timestamp
        moments.sort(key=lambda m: m.timestamp)
        return moments

    def compute_integrated_moment(self) -> Optional[ConsciousMoment]:
        """
        Compute integrated conscious moment across processors.

        Combines moments from all processors into unified experience.

        Returns:
            Integrated moment or None
        """
        moments = self.get_conscious_moments()
        if not moments:
            return None

        # Get most recent moment
        latest = moments[-1]

        # If we have consciousness engine, compute Φ
        if self._consciousness_engine:
            # Convert content to binary state
            binary_state = (latest.content > 0).astype(np.float32)

            try:
                from eircl.consciousness_engine import ConsciousnessEngine
                if isinstance(self._consciousness_engine, ConsciousnessEngine):
                    phi_result = self._consciousness_engine.compute_phi(binary_state)
                    latest.integrated_info = phi_result.phi
            except Exception:
                pass

        return latest

    def get_statistics(self) -> Dict[str, Any]:
        """Get engine statistics."""
        processor_stats = [p.get_statistics() for p in self.processors]

        total_moments = sum(s['total_conscious_moments'] for s in processor_stats)
        avg_rate = np.mean([s['moment_rate_hz'] for s in processor_stats])

        return {
            'num_processors': self.num_processors,
            'running': self._running,
            'total_conscious_moments': total_moments,
            'average_moment_rate_hz': avg_rate,
            'processor_stats': processor_stats,
        }
