"""
Transition Probability Matrix (TPM) Generator
==============================================

Implements TPM generation for IIT 4.0 consciousness calculations.

The TPM defines the probability distribution of future states given current states,
capturing the causal structure of a system. For a system with n binary elements,
the TPM has dimensions 2^n × 2^n in state-by-state format, or 2^n × n in
state-by-node format.

Theoretical Background:
    The TPM encodes the intrinsic causal structure of a system - how each state
    causally constrains future states. This is essential for computing integrated
    information, as Φ measures how much the whole system's cause-effect structure
    exceeds that of its parts.

    For IIT 4.0, we use:
    - State-by-node format: Each row represents a system state, each column
      represents the probability that node j is ON in the next state
    - Conditional independence assumption: Nodes update based on their inputs

GPU Acceleration:
    Uses CuPy when available for parallel TPM computation on large systems.

Reference:
    Albantakis, L., et al. (2023). Integrated information theory (IIT) 4.0.
    arXiv preprint arXiv:2212.14787.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Callable, List, Tuple, Union, TYPE_CHECKING
from dataclasses import dataclass, field
import itertools
from functools import lru_cache
import warnings

# GPU acceleration imports
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False

try:
    from scipy import sparse
    SPARSE_AVAILABLE = True
except ImportError:
    sparse = None
    SPARSE_AVAILABLE = False


@dataclass
class TPMConfig:
    """
    Configuration for TPM generation.

    Attributes:
        num_elements: Number of binary elements in the system
        noise_level: Probabilistic noise in state transitions (0.0 = deterministic)
        use_gpu: Enable GPU acceleration if available
        use_sparse: Use sparse matrices for memory efficiency
        state_by_node: Use state-by-node format (vs state-by-state)
        deterministic: If True, TPM entries are 0 or 1 only

    Example:
        >>> config = TPMConfig(num_elements=8, use_gpu=True)
        >>> config.num_states
        256
    """
    num_elements: int
    noise_level: float = 0.0
    use_gpu: bool = True
    use_sparse: bool = True
    state_by_node: bool = True
    deterministic: bool = False

    def __post_init__(self):
        if self.num_elements < 1:
            raise ValueError("num_elements must be positive")
        if not 0 <= self.noise_level <= 1:
            raise ValueError("noise_level must be between 0 and 1")
        if self.use_gpu and not GPU_AVAILABLE:
            warnings.warn("GPU requested but CuPy not available, falling back to CPU")
            self.use_gpu = False

    @property
    def num_states(self) -> int:
        """Total number of possible system states (2^n)."""
        return 2 ** self.num_elements

    @property
    def tpm_shape(self) -> Tuple[int, ...]:
        """Shape of the TPM matrix."""
        if self.state_by_node:
            return (self.num_states, self.num_elements)
        return (self.num_states, self.num_states)


@dataclass
class ConnectionMatrix:
    """
    Connectivity matrix defining causal relationships between elements.

    The connection matrix C[i,j] indicates the connection strength from
    element j to element i. This determines how each element's state
    depends on the states of other elements.

    Attributes:
        weights: n×n matrix of connection weights
        threshold: Activation threshold for each element
        activation_fn: Activation function type ('sigmoid', 'step', 'linear')
    """
    weights: np.ndarray
    threshold: np.ndarray = field(default=None)
    activation_fn: str = "sigmoid"

    def __post_init__(self):
        if self.threshold is None:
            self.threshold = np.zeros(self.weights.shape[0])

        if self.weights.shape[0] != self.weights.shape[1]:
            raise ValueError("Connection matrix must be square")

        if len(self.threshold) != self.weights.shape[0]:
            raise ValueError("Threshold vector must match matrix dimensions")

    @classmethod
    def random(cls, n: int, density: float = 0.5, seed: int = None) -> 'ConnectionMatrix':
        """
        Generate a random connection matrix.

        Args:
            n: Number of elements
            density: Fraction of non-zero connections (0 to 1)
            seed: Random seed for reproducibility

        Returns:
            ConnectionMatrix with random weights
        """
        rng = np.random.default_rng(seed)
        weights = rng.random((n, n)) * 2 - 1  # Range [-1, 1]
        mask = rng.random((n, n)) < density
        weights *= mask
        threshold = rng.random(n) * 0.5
        return cls(weights=weights, threshold=threshold)

    @classmethod
    def fully_connected(cls, n: int, weight: float = 1.0) -> 'ConnectionMatrix':
        """Create a fully connected network with uniform weights."""
        weights = np.ones((n, n)) * weight
        np.fill_diagonal(weights, 0)  # No self-connections
        return cls(weights=weights)


class TransitionProbabilityMatrix:
    """
    Generates and manages Transition Probability Matrices for IIT calculations.

    The TPM is the fundamental data structure in IIT, encoding the causal
    structure of a system. This class provides efficient generation using
    vectorized operations and optional GPU acceleration.

    The TPM can be generated from:
    1. A connection matrix defining element interactions
    2. A custom transition function
    3. Observed state transition data

    Attributes:
        config: TPM configuration parameters
        connection_matrix: Connectivity defining causal structure
        tpm: The computed transition probability matrix

    Example:
        >>> config = TPMConfig(num_elements=4)
        >>> conn = ConnectionMatrix.random(4, density=0.6)
        >>> tpm_gen = TransitionProbabilityMatrix(config, conn)
        >>> tpm = tpm_gen.generate()
        >>> print(f"TPM shape: {tpm.shape}")
        TPM shape: (16, 4)

    Mathematical Details:
        For a system with n elements, the state-by-node TPM has entry [s, i]
        equal to P(x_i^(t+1) = 1 | S^t = s), the probability that element i
        is ON at t+1 given the system is in state s at time t.

        With sigmoid activation:
        P(x_i = 1 | s) = σ(Σ_j w_ij * s_j - θ_i)

        where w_ij are connection weights, s_j is element j's state (0 or 1),
        and θ_i is element i's threshold.
    """

    def __init__(
        self,
        config: TPMConfig,
        connection_matrix: Optional[ConnectionMatrix] = None,
        custom_transition_fn: Optional[Callable] = None
    ):
        """
        Initialize the TPM generator.

        Args:
            config: Configuration specifying system parameters
            connection_matrix: Optional connectivity matrix
            custom_transition_fn: Optional custom state transition function
                Signature: fn(state: np.ndarray) -> np.ndarray
                Returns probability of each element being ON
        """
        self.config = config
        self.connection_matrix = connection_matrix
        self.custom_transition_fn = custom_transition_fn
        self._tpm: Optional[np.ndarray] = None
        self._tpm_gpu = None

        # Pre-compute all possible states for efficiency
        self._all_states = self._generate_all_states()

    def _generate_all_states(self) -> np.ndarray:
        """
        Generate all 2^n binary states.

        Returns:
            Array of shape (2^n, n) containing all binary states
        """
        n = self.config.num_elements
        # Use bit manipulation for efficiency
        states = np.array([
            [(i >> j) & 1 for j in range(n)]
            for i in range(2 ** n)
        ], dtype=np.float32)
        return states

    def _sigmoid(self, x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """
        Sigmoid activation function with numerical stability.

        Args:
            x: Input values
            temperature: Temperature parameter (higher = softer)

        Returns:
            Sigmoid output in range [0, 1]
        """
        x_scaled = x / temperature
        # Clip for numerical stability
        x_scaled = np.clip(x_scaled, -500, 500)
        return 1.0 / (1.0 + np.exp(-x_scaled))

    def _step(self, x: np.ndarray) -> np.ndarray:
        """Heaviside step function."""
        return (x > 0).astype(np.float32)

    def _compute_transition_probabilities(
        self,
        current_states: np.ndarray
    ) -> np.ndarray:
        """
        Compute transition probabilities for all states.

        For each state s and element i, computes P(x_i = 1 | s).

        Args:
            current_states: Array of shape (num_states, num_elements)

        Returns:
            TPM of shape (num_states, num_elements) in state-by-node format
        """
        if self.custom_transition_fn is not None:
            # Use custom transition function
            return np.array([
                self.custom_transition_fn(state)
                for state in current_states
            ])

        if self.connection_matrix is None:
            raise ValueError("Either connection_matrix or custom_transition_fn required")

        weights = self.connection_matrix.weights
        threshold = self.connection_matrix.threshold

        # Compute weighted sum of inputs for each element
        # input_i = Σ_j w_ij * s_j
        inputs = current_states @ weights.T  # Shape: (num_states, num_elements)

        # Subtract threshold
        activations = inputs - threshold

        # Apply activation function
        if self.connection_matrix.activation_fn == "sigmoid":
            probs = self._sigmoid(activations)
        elif self.connection_matrix.activation_fn == "step":
            probs = self._step(activations)
        elif self.connection_matrix.activation_fn == "linear":
            probs = np.clip(activations, 0, 1)
        else:
            raise ValueError(f"Unknown activation: {self.connection_matrix.activation_fn}")

        # Add noise if specified
        if self.config.noise_level > 0:
            noise = self.config.noise_level
            probs = probs * (1 - noise) + 0.5 * noise

        # Make deterministic if requested
        if self.config.deterministic:
            probs = (probs > 0.5).astype(np.float32)

        return probs.astype(np.float32)

    def _compute_transition_probabilities_gpu(
        self,
        current_states: np.ndarray
    ) -> np.ndarray:
        """
        GPU-accelerated TPM computation using CuPy.

        Provides significant speedup for large systems (n > 16).

        Args:
            current_states: Array of shape (num_states, num_elements)

        Returns:
            TPM as numpy array (transferred from GPU)
        """
        if not GPU_AVAILABLE or not self.config.use_gpu:
            return self._compute_transition_probabilities(current_states)

        if self.connection_matrix is None:
            raise ValueError("GPU computation requires connection_matrix")

        # Transfer to GPU
        states_gpu = cp.asarray(current_states)
        weights_gpu = cp.asarray(self.connection_matrix.weights)
        threshold_gpu = cp.asarray(self.connection_matrix.threshold)

        # Compute on GPU
        inputs = cp.dot(states_gpu, weights_gpu.T)
        activations = inputs - threshold_gpu

        # Sigmoid on GPU
        activations = cp.clip(activations, -500, 500)
        probs = 1.0 / (1.0 + cp.exp(-activations))

        # Transfer back to CPU
        return cp.asnumpy(probs).astype(np.float32)

    def generate(self) -> np.ndarray:
        """
        Generate the complete TPM.

        This is the main entry point for TPM generation. Uses GPU if
        available and configured, otherwise falls back to CPU.

        Returns:
            TPM of shape (2^n, n) for state-by-node format, or
            (2^n, 2^n) for state-by-state format

        Raises:
            ValueError: If neither connection_matrix nor custom_transition_fn provided
        """
        # Compute state-by-node TPM
        if self.config.use_gpu and GPU_AVAILABLE:
            tpm_sbn = self._compute_transition_probabilities_gpu(self._all_states)
        else:
            tpm_sbn = self._compute_transition_probabilities(self._all_states)

        if self.config.state_by_node:
            self._tpm = tpm_sbn
            return self._tpm

        # Convert to state-by-state format if requested
        self._tpm = self._convert_to_state_by_state(tpm_sbn)
        return self._tpm

    def _convert_to_state_by_state(self, tpm_sbn: np.ndarray) -> np.ndarray:
        """
        Convert state-by-node TPM to state-by-state format.

        State-by-state format: entry [s, s'] = P(S^(t+1) = s' | S^t = s)

        Assumes conditional independence of elements given current state.

        Args:
            tpm_sbn: State-by-node TPM of shape (num_states, num_elements)

        Returns:
            State-by-state TPM of shape (num_states, num_states)
        """
        num_states = self.config.num_states
        n = self.config.num_elements

        tpm_sbs = np.zeros((num_states, num_states), dtype=np.float32)

        for s in range(num_states):
            # Probability of each element being ON from state s
            p_on = tpm_sbn[s]  # Shape: (n,)

            for s_next in range(num_states):
                # Compute joint probability of next state
                prob = 1.0
                for i in range(n):
                    bit = (s_next >> i) & 1
                    if bit:
                        prob *= p_on[i]
                    else:
                        prob *= (1 - p_on[i])
                tpm_sbs[s, s_next] = prob

        return tpm_sbs

    def get_sparse(self) -> 'sparse.csr_matrix':
        """
        Get TPM as sparse matrix for memory-efficient operations.

        Useful for large systems where TPM is mostly zeros.

        Returns:
            Sparse CSR matrix representation of TPM

        Raises:
            RuntimeError: If scipy not available or TPM not generated
        """
        if not SPARSE_AVAILABLE:
            raise RuntimeError("scipy required for sparse matrices")

        if self._tpm is None:
            self.generate()

        return sparse.csr_matrix(self._tpm)

    def marginalize(self, elements: List[int]) -> np.ndarray:
        """
        Marginalize TPM over specified elements.

        Creates a reduced TPM for a subset of elements, integrating out
        the others. This is essential for computing phi of subsystems.

        Args:
            elements: Indices of elements to keep

        Returns:
            Marginalized TPM for the subsystem
        """
        if self._tpm is None:
            self.generate()

        if not self.config.state_by_node:
            raise NotImplementedError("Marginalization only for state-by-node format")

        n_sub = len(elements)
        num_sub_states = 2 ** n_sub

        # Map full states to subsystem states
        marginalized = np.zeros((num_sub_states, n_sub), dtype=np.float32)
        counts = np.zeros(num_sub_states, dtype=np.int32)

        for s in range(self.config.num_states):
            # Extract subsystem state
            sub_state_idx = sum(
                ((s >> e) & 1) << i
                for i, e in enumerate(elements)
            )

            # Accumulate probabilities for subsystem elements
            for i, e in enumerate(elements):
                marginalized[sub_state_idx, i] += self._tpm[s, e]
            counts[sub_state_idx] += 1

        # Average
        marginalized /= counts[:, np.newaxis]
        return marginalized

    @property
    def tpm(self) -> np.ndarray:
        """Access the generated TPM, generating if needed."""
        if self._tpm is None:
            self.generate()
        return self._tpm

    def validate(self) -> bool:
        """
        Validate the TPM satisfies probability constraints.

        Checks:
        - All entries in [0, 1]
        - Rows sum to 1 (for state-by-state format)

        Returns:
            True if valid, raises ValueError otherwise
        """
        if self._tpm is None:
            raise ValueError("TPM not yet generated")

        # Check range
        if np.any(self._tpm < 0) or np.any(self._tpm > 1):
            raise ValueError("TPM entries must be in [0, 1]")

        # Check row sums for state-by-state format
        if not self.config.state_by_node:
            row_sums = self._tpm.sum(axis=1)
            if not np.allclose(row_sums, 1.0, rtol=1e-5):
                raise ValueError("TPM rows must sum to 1 for state-by-state format")

        return True

    def from_observations(
        self,
        state_transitions: List[Tuple[np.ndarray, np.ndarray]],
        smoothing: float = 1e-10
    ) -> np.ndarray:
        """
        Estimate TPM from observed state transitions.

        Uses maximum likelihood estimation with Laplace smoothing.

        Args:
            state_transitions: List of (current_state, next_state) pairs
            smoothing: Laplace smoothing parameter

        Returns:
            Estimated TPM
        """
        if self.config.state_by_node:
            counts = np.zeros((self.config.num_states, self.config.num_elements))
            totals = np.zeros(self.config.num_states)

            for current, next_state in state_transitions:
                current_idx = self._state_to_index(current)
                totals[current_idx] += 1
                for i, bit in enumerate(next_state):
                    if bit:
                        counts[current_idx, i] += 1

            # Avoid division by zero
            totals = np.maximum(totals, smoothing)
            self._tpm = (counts + smoothing) / (totals[:, np.newaxis] + 2 * smoothing)
        else:
            counts = np.zeros((self.config.num_states, self.config.num_states))

            for current, next_state in state_transitions:
                current_idx = self._state_to_index(current)
                next_idx = self._state_to_index(next_state)
                counts[current_idx, next_idx] += 1

            # Normalize rows
            row_sums = counts.sum(axis=1, keepdims=True)
            row_sums = np.maximum(row_sums, smoothing)
            self._tpm = (counts + smoothing) / (row_sums + self.config.num_states * smoothing)

        return self._tpm

    def _state_to_index(self, state: np.ndarray) -> int:
        """Convert binary state vector to integer index."""
        return int(sum(bit << i for i, bit in enumerate(state)))

    def _index_to_state(self, idx: int) -> np.ndarray:
        """Convert integer index to binary state vector."""
        return np.array([
            (idx >> i) & 1
            for i in range(self.config.num_elements)
        ], dtype=np.float32)


def create_example_tpm(system_type: str = "majority_gate") -> TransitionProbabilityMatrix:
    """
    Create example TPMs for testing and demonstration.

    Available systems:
        - 'majority_gate': 3-element majority vote gate
        - 'xor_gate': 2-element XOR gate
        - 'copy_gate': Each element copies from previous
        - 'random': Random connectivity

    Args:
        system_type: Type of example system

    Returns:
        Configured TransitionProbabilityMatrix
    """
    if system_type == "majority_gate":
        # 3-element majority gate: output is majority of inputs
        n = 3
        config = TPMConfig(num_elements=n, deterministic=True)

        def majority_fn(state):
            total = sum(state)
            return np.array([float(total >= 2)] * 3)

        return TransitionProbabilityMatrix(config, custom_transition_fn=majority_fn)

    elif system_type == "xor_gate":
        n = 2
        config = TPMConfig(num_elements=n, deterministic=True)

        def xor_fn(state):
            xor = int(state[0]) ^ int(state[1])
            return np.array([float(xor), float(xor)])

        return TransitionProbabilityMatrix(config, custom_transition_fn=xor_fn)

    elif system_type == "copy_gate":
        n = 4
        config = TPMConfig(num_elements=n, deterministic=True)
        weights = np.zeros((n, n))
        for i in range(n):
            weights[i, (i - 1) % n] = 2.0  # Copy from previous element
        conn = ConnectionMatrix(weights, threshold=np.ones(n) * 0.5, activation_fn="step")
        return TransitionProbabilityMatrix(config, conn)

    elif system_type == "random":
        n = 5
        config = TPMConfig(num_elements=n, noise_level=0.1)
        conn = ConnectionMatrix.random(n, density=0.5, seed=42)
        return TransitionProbabilityMatrix(config, conn)

    else:
        raise ValueError(f"Unknown system type: {system_type}")
