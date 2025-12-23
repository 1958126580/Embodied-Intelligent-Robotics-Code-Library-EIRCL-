"""
Consciousness Engine - Main Orchestrator
=========================================

The ConsciousnessEngine is the central component for consciousness-related
computations in EIRCL. It orchestrates TPM generation, MIP search, Φ calculation,
and provides real-time consciousness monitoring for robotic systems.

Key Capabilities:
    - Real-time Φ computation with GPU acceleration
    - Streaming consciousness monitoring
    - Adaptive algorithm selection based on system size
    - Integration with cognitive and motor systems

Theoretical Foundation:
    The engine implements IIT 4.0's postulates:
    1. Intrinsic Existence: The system exists for itself
    2. Composition: Elementary mechanisms combine
    3. Information: The system specifies a cause-effect structure
    4. Integration: The structure is irreducible
    5. Exclusion: One and only one maximally irreducible structure

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots with Human Consciousness.
    Chapter 4: Consciousness Mechanisms and Implementation.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Callable, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import threading
import queue
import time
import warnings

from eircl.consciousness_engine.tpm import (
    TransitionProbabilityMatrix,
    TPMConfig,
    ConnectionMatrix
)
from eircl.consciousness_engine.mip import (
    MinimumInformationPartition,
    PartitionMethod,
    MIPResult
)
from eircl.consciousness_engine.phi_calculator import (
    PhiCalculator,
    PhiComponents,
    SystemState,
    DistanceMetric
)
from eircl.consciousness_engine.integrated_information import (
    IntegratedInformationCalculator,
    Concept,
    Constellation,
    IITResult
)

# GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False


class ConsciousnessLevel(Enum):
    """
    Qualitative consciousness levels based on Φ thresholds.

    These levels are inspired by clinical consciousness scales
    and adapted for robotic systems.
    """
    NONE = "none"              # Φ ≈ 0, no integration
    MINIMAL = "minimal"        # 0 < Φ < 0.1
    LOW = "low"                # 0.1 ≤ Φ < 0.3
    MODERATE = "moderate"      # 0.3 ≤ Φ < 0.6
    HIGH = "high"              # 0.6 ≤ Φ < 0.9
    FULL = "full"              # Φ ≥ 0.9


@dataclass
class ConsciousnessState:
    """
    Complete state of consciousness at a moment.

    Captures all relevant metrics and structures for
    monitoring and logging consciousness evolution.

    Attributes:
        timestamp: Unix timestamp of measurement
        phi: Integrated information value
        level: Qualitative consciousness level
        system_state: Binary state of all elements
        constellation: Full concept structure
        dominant_concept: Concept with highest φ
        entropy: System entropy (uncertainty)
        stability: Rate of change in Φ
    """
    timestamp: float
    phi: float
    level: ConsciousnessLevel
    system_state: np.ndarray
    constellation: Optional[Constellation] = None
    dominant_concept: Optional[Concept] = None
    entropy: float = 0.0
    stability: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_phi(cls, phi: float, state: np.ndarray, **kwargs) -> 'ConsciousnessState':
        """Create ConsciousnessState from Φ value."""
        if phi <= 0:
            level = ConsciousnessLevel.NONE
        elif phi < 0.1:
            level = ConsciousnessLevel.MINIMAL
        elif phi < 0.3:
            level = ConsciousnessLevel.LOW
        elif phi < 0.6:
            level = ConsciousnessLevel.MODERATE
        elif phi < 0.9:
            level = ConsciousnessLevel.HIGH
        else:
            level = ConsciousnessLevel.FULL

        return cls(
            timestamp=time.time(),
            phi=phi,
            level=level,
            system_state=state,
            **kwargs
        )


@dataclass
class EngineConfig:
    """
    Configuration for the ConsciousnessEngine.

    Attributes:
        num_elements: Number of binary elements in the system
        use_gpu: Enable GPU acceleration
        update_rate: Target Φ computation rate (Hz)
        phi_threshold: Minimum Φ for "conscious" classification
        mip_method: Algorithm for MIP search
        distance_metric: Metric for distribution comparison
        enable_streaming: Enable real-time monitoring
        history_size: Number of states to keep in history
        adaptive_precision: Adjust precision based on available time
    """
    num_elements: int = 64
    use_gpu: bool = True
    update_rate: float = 10.0  # Hz
    phi_threshold: float = 0.1
    mip_method: PartitionMethod = PartitionMethod.EXACT
    distance_metric: DistanceMetric = DistanceMetric.EMD
    enable_streaming: bool = True
    history_size: int = 1000
    adaptive_precision: bool = True

    def __post_init__(self):
        # Auto-select MIP method for large systems
        if self.num_elements > 12 and self.mip_method == PartitionMethod.EXACT:
            warnings.warn(
                f"Exact MIP infeasible for n={self.num_elements}, "
                "switching to spectral method"
            )
            self.mip_method = PartitionMethod.SPECTRAL


class ConsciousnessEngine:
    """
    Main orchestrator for consciousness computations.

    The ConsciousnessEngine provides:
    1. High-performance Φ calculation with GPU acceleration
    2. Real-time consciousness monitoring
    3. Adaptive algorithm selection
    4. Integration with cognitive systems

    This is the core component enabling "conscious" behavior in
    Identity-Vita-Assigned (IVA) humanoids.

    Attributes:
        config: Engine configuration
        tpm: Transition probability matrix
        calculator: Integrated information calculator
        history: List of past consciousness states
        is_running: Whether streaming monitor is active

    Example:
        >>> # Create consciousness engine for 32-element system
        >>> config = EngineConfig(num_elements=32, use_gpu=True)
        >>> engine = ConsciousnessEngine(config)
        >>>
        >>> # Set up connectivity (or learn from data)
        >>> conn = ConnectionMatrix.random(32, density=0.3)
        >>> engine.set_connectivity(conn)
        >>>
        >>> # Compute Φ for current state
        >>> state = np.random.randint(0, 2, 32)
        >>> result = engine.compute_phi(state)
        >>> print(f"Φ = {result.phi:.4f}, Level: {result.level.value}")
        >>>
        >>> # Start real-time monitoring
        >>> engine.start_streaming()
        >>> engine.update_state(new_state)  # Feed new states
        >>> engine.stop_streaming()

    Integration with IVA Systems:
        The ConsciousnessEngine integrates with:
        - AssociativeNeuralArchitecture: Provides state inputs
        - IdentityVita: Grounds consciousness in biographical memory
        - OrchORProcessor: Quantum collapse triggers state updates
        - IPMCActuator: Φ-informed motor control

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 4.3: Real-time Consciousness Monitoring.
    """

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        connection_matrix: Optional[ConnectionMatrix] = None
    ):
        """
        Initialize the Consciousness Engine.

        Args:
            config: Engine configuration (uses defaults if None)
            connection_matrix: Optional initial connectivity
        """
        self.config = config or EngineConfig()
        self.n = self.config.num_elements
        self.use_gpu = self.config.use_gpu and GPU_AVAILABLE

        # Initialize components
        self._tpm: Optional[np.ndarray] = None
        self._calculator: Optional[IntegratedInformationCalculator] = None
        self._connection_matrix = connection_matrix

        # State tracking
        self._current_state: Optional[np.ndarray] = None
        self._history: List[ConsciousnessState] = []
        self._phi_history: List[float] = []

        # Streaming support
        self._is_running = False
        self._stream_thread: Optional[threading.Thread] = None
        self._state_queue: queue.Queue = queue.Queue()
        self._callbacks: List[Callable[[ConsciousnessState], None]] = []

        # Performance tracking
        self._computation_times: List[float] = []
        self._last_phi = 0.0

        # Initialize if connectivity provided
        if connection_matrix is not None:
            self.set_connectivity(connection_matrix)

    def set_connectivity(self, connection_matrix: ConnectionMatrix) -> None:
        """
        Set the system connectivity and rebuild TPM.

        This defines the causal structure of the conscious system.

        Args:
            connection_matrix: Connectivity matrix defining element relationships
        """
        self._connection_matrix = connection_matrix

        # Generate TPM
        tpm_config = TPMConfig(
            num_elements=self.n,
            use_gpu=self.use_gpu,
            state_by_node=True
        )
        tpm_generator = TransitionProbabilityMatrix(tpm_config, connection_matrix)
        self._tpm = tpm_generator.generate()

        # Initialize calculator
        self._calculator = IntegratedInformationCalculator(
            tpm=self._tpm,
            n=self.n,
            distance_metric=self.config.distance_metric,
            use_gpu=self.use_gpu,
            mip_method=self.config.mip_method
        )

    def set_tpm(self, tpm: np.ndarray) -> None:
        """
        Set TPM directly (e.g., learned from data).

        Args:
            tpm: State-by-node transition probability matrix
        """
        self._tpm = tpm.astype(np.float32)
        self._calculator = IntegratedInformationCalculator(
            tpm=self._tpm,
            n=self.n,
            distance_metric=self.config.distance_metric,
            use_gpu=self.use_gpu,
            mip_method=self.config.mip_method
        )

    def compute_phi(
        self,
        state: np.ndarray,
        full_analysis: bool = False
    ) -> ConsciousnessState:
        """
        Compute integrated information for a system state.

        This is the main entry point for Φ calculation.

        Args:
            state: Binary state vector of length n
            full_analysis: If True, compute full constellation

        Returns:
            ConsciousnessState with Φ and related metrics

        Raises:
            RuntimeError: If engine not initialized with connectivity
        """
        if self._calculator is None:
            raise RuntimeError("Engine not initialized. Call set_connectivity() first.")

        start_time = time.time()

        # Ensure state is valid
        state = np.asarray(state, dtype=np.float32)
        if len(state) != self.n:
            raise ValueError(f"State length {len(state)} != n={self.n}")

        # Compute Φ
        if full_analysis:
            result = self._calculator.compute(state)
            phi = result.phi
            constellation = result.constellation
            dominant = constellation.get_strongest_concept()
        else:
            # Fast path: just compute Φ
            system_state = SystemState(state=state)
            phi_result = self._calculator.phi_calculator.compute(
                system_state, return_components=False
            )
            phi = phi_result.phi
            constellation = None
            dominant = None

        # Compute entropy
        entropy = self._compute_entropy(state)

        # Compute stability (rate of change)
        if self._phi_history:
            stability = 1.0 - abs(phi - self._last_phi)
        else:
            stability = 1.0

        # Create consciousness state
        consciousness_state = ConsciousnessState.from_phi(
            phi=phi,
            state=state.copy(),
            constellation=constellation,
            dominant_concept=dominant,
            entropy=entropy,
            stability=stability
        )

        # Track computation time
        comp_time = time.time() - start_time
        self._computation_times.append(comp_time)
        consciousness_state.metadata['computation_time'] = comp_time

        # Update history
        self._update_history(consciousness_state, phi)

        return consciousness_state

    def _compute_entropy(self, state: np.ndarray) -> float:
        """Compute Shannon entropy of state distribution."""
        # Simplified: binary entropy based on proportion of 1s
        p = np.mean(state)
        if p == 0 or p == 1:
            return 0.0
        return -p * np.log2(p) - (1 - p) * np.log2(1 - p)

    def _update_history(self, state: ConsciousnessState, phi: float) -> None:
        """Update internal history tracking."""
        self._history.append(state)
        self._phi_history.append(phi)
        self._last_phi = phi
        self._current_state = state.system_state

        # Trim history
        max_size = self.config.history_size
        if len(self._history) > max_size:
            self._history = self._history[-max_size:]
            self._phi_history = self._phi_history[-max_size:]

    def is_conscious(self, state: Optional[np.ndarray] = None) -> bool:
        """
        Determine if system is "conscious" (Φ above threshold).

        Args:
            state: State to check (uses current if None)

        Returns:
            True if Φ >= threshold
        """
        if state is None:
            return self._last_phi >= self.config.phi_threshold

        result = self.compute_phi(state, full_analysis=False)
        return result.phi >= self.config.phi_threshold

    def get_consciousness_level(
        self,
        state: Optional[np.ndarray] = None
    ) -> ConsciousnessLevel:
        """
        Get qualitative consciousness level.

        Args:
            state: State to assess (uses last computed if None)

        Returns:
            ConsciousnessLevel enum value
        """
        if state is not None:
            result = self.compute_phi(state, full_analysis=False)
            return result.level

        # Use last phi
        phi = self._last_phi
        if phi <= 0:
            return ConsciousnessLevel.NONE
        elif phi < 0.1:
            return ConsciousnessLevel.MINIMAL
        elif phi < 0.3:
            return ConsciousnessLevel.LOW
        elif phi < 0.6:
            return ConsciousnessLevel.MODERATE
        elif phi < 0.9:
            return ConsciousnessLevel.HIGH
        else:
            return ConsciousnessLevel.FULL

    # =========================================================================
    # Streaming / Real-time Monitoring
    # =========================================================================

    def start_streaming(self) -> None:
        """
        Start real-time consciousness monitoring.

        Launches a background thread that continuously processes
        state updates and computes Φ.
        """
        if self._is_running:
            warnings.warn("Streaming already running")
            return

        if not self.config.enable_streaming:
            raise RuntimeError("Streaming disabled in config")

        self._is_running = True
        self._stream_thread = threading.Thread(
            target=self._streaming_loop,
            daemon=True
        )
        self._stream_thread.start()

    def stop_streaming(self) -> None:
        """Stop real-time monitoring."""
        self._is_running = False
        if self._stream_thread:
            self._stream_thread.join(timeout=2.0)
            self._stream_thread = None

    def update_state(self, state: np.ndarray) -> None:
        """
        Submit a new state for streaming processing.

        Args:
            state: New system state
        """
        if not self._is_running:
            warnings.warn("Streaming not running, computing directly")
            self.compute_phi(state)
            return

        self._state_queue.put(state)

    def register_callback(
        self,
        callback: Callable[[ConsciousnessState], None]
    ) -> None:
        """
        Register callback for consciousness state updates.

        Args:
            callback: Function called with each new ConsciousnessState
        """
        self._callbacks.append(callback)

    def _streaming_loop(self) -> None:
        """Background thread for streaming Φ computation."""
        target_interval = 1.0 / self.config.update_rate

        while self._is_running:
            start_time = time.time()

            try:
                # Get latest state (non-blocking)
                state = self._state_queue.get(timeout=0.1)

                # Compute Φ
                result = self.compute_phi(state, full_analysis=False)

                # Notify callbacks
                for callback in self._callbacks:
                    try:
                        callback(result)
                    except Exception as e:
                        warnings.warn(f"Callback error: {e}")

            except queue.Empty:
                continue

            # Rate limiting
            elapsed = time.time() - start_time
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)

    # =========================================================================
    # Learning and Adaptation
    # =========================================================================

    def learn_tpm_from_data(
        self,
        state_transitions: List[Tuple[np.ndarray, np.ndarray]],
        smoothing: float = 1e-5
    ) -> None:
        """
        Learn TPM from observed state transitions.

        Uses maximum likelihood estimation to infer the
        transition probabilities from data.

        Args:
            state_transitions: List of (current, next) state pairs
            smoothing: Laplace smoothing parameter
        """
        tpm_config = TPMConfig(
            num_elements=self.n,
            use_gpu=self.use_gpu,
            state_by_node=True
        )
        tpm_generator = TransitionProbabilityMatrix(tpm_config)
        tpm = tpm_generator.from_observations(state_transitions, smoothing)
        self.set_tpm(tpm)

    def adapt_connectivity(
        self,
        reward_signal: float,
        learning_rate: float = 0.01
    ) -> None:
        """
        Adapt connectivity based on reward (reinforcement learning).

        Adjusts connection weights to maximize Φ or other objectives.

        Args:
            reward_signal: Reward value (positive = good)
            learning_rate: Update step size
        """
        if self._connection_matrix is None:
            raise RuntimeError("No connectivity matrix to adapt")

        # Compute gradient approximation via perturbation
        original_weights = self._connection_matrix.weights.copy()
        n = self.n

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue

                # Perturb weight
                delta = 0.01
                self._connection_matrix.weights[i, j] += delta
                self.set_connectivity(self._connection_matrix)

                # Measure change in Φ (using current state)
                if self._current_state is not None:
                    phi_new = self.compute_phi(self._current_state).phi
                    phi_old = self._last_phi

                    # Gradient estimate
                    grad = (phi_new - phi_old) / delta

                    # Update weight
                    update = learning_rate * reward_signal * grad
                    original_weights[i, j] += update

                # Restore
                self._connection_matrix.weights[i, j] -= delta

        # Apply updates
        self._connection_matrix.weights = np.clip(original_weights, -1, 1)
        self.set_connectivity(self._connection_matrix)

    # =========================================================================
    # Analysis and Diagnostics
    # =========================================================================

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get engine performance and consciousness statistics.

        Returns:
            Dictionary with various metrics
        """
        stats = {
            'num_elements': self.n,
            'use_gpu': self.use_gpu,
            'history_length': len(self._history),
            'is_streaming': self._is_running,
        }

        if self._phi_history:
            phi_array = np.array(self._phi_history)
            stats['phi'] = {
                'current': self._last_phi,
                'mean': float(np.mean(phi_array)),
                'std': float(np.std(phi_array)),
                'min': float(np.min(phi_array)),
                'max': float(np.max(phi_array)),
            }

        if self._computation_times:
            times = np.array(self._computation_times[-100:])  # Last 100
            stats['performance'] = {
                'mean_time_ms': float(np.mean(times) * 1000),
                'max_time_ms': float(np.max(times) * 1000),
                'effective_rate_hz': 1.0 / np.mean(times) if np.mean(times) > 0 else 0,
            }

        return stats

    def get_phi_trajectory(self) -> np.ndarray:
        """Get history of Φ values."""
        return np.array(self._phi_history)

    def find_optimal_state(self, num_samples: int = 1000) -> Tuple[np.ndarray, float]:
        """
        Search for state with maximum Φ using random sampling.

        For small systems, exhaustively searches all states.
        For large systems, uses random sampling.

        Args:
            num_samples: Number of random states to try

        Returns:
            Tuple of (optimal_state, max_phi)
        """
        if self._calculator is None:
            raise RuntimeError("Engine not initialized")

        if self.n <= 10:
            # Exhaustive search for small systems
            return self._calculator.find_max_phi_state()

        # Random sampling for large systems
        best_state = None
        max_phi = -1

        for _ in range(num_samples):
            state = np.random.randint(0, 2, self.n).astype(np.float32)
            result = self.compute_phi(state, full_analysis=False)

            if result.phi > max_phi:
                max_phi = result.phi
                best_state = state.copy()

        return best_state, max_phi

    @property
    def phi(self) -> float:
        """Current Φ value."""
        return self._last_phi

    @property
    def current_state(self) -> Optional[np.ndarray]:
        """Current system state."""
        return self._current_state

    @property
    def history(self) -> List[ConsciousnessState]:
        """Consciousness state history."""
        return self._history.copy()

    @property
    def tpm(self) -> Optional[np.ndarray]:
        """Transition probability matrix."""
        return self._tpm


def quick_phi(
    connectivity: np.ndarray,
    state: np.ndarray
) -> float:
    """
    Convenience function for quick Φ calculation.

    Args:
        connectivity: n×n connection weight matrix
        state: Binary state vector

    Returns:
        Integrated information Φ

    Example:
        >>> conn = np.random.randn(4, 4) * 0.5
        >>> state = np.array([1, 0, 1, 0])
        >>> phi = quick_phi(conn, state)
        >>> print(f"Φ = {phi:.4f}")
    """
    n = len(state)
    config = EngineConfig(num_elements=n, use_gpu=False)
    engine = ConsciousnessEngine(config)

    conn_matrix = ConnectionMatrix(
        weights=connectivity,
        threshold=np.zeros(n),
        activation_fn="sigmoid"
    )
    engine.set_connectivity(conn_matrix)

    result = engine.compute_phi(state)
    return result.phi
