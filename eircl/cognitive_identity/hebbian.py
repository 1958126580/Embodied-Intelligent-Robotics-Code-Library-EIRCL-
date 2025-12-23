"""
Hebbian Learning System
=======================

Implements various Hebbian and anti-Hebbian learning rules for the
Associative Neural Architecture (ANR). These local learning rules
enable association formation without backpropagation.

Theoretical Foundation:
    Hebbian learning is based on Hebb's postulate (1949):
    "When an axon of cell A is near enough to excite cell B and repeatedly
    or persistently takes part in firing it, some growth process or metabolic
    change takes place in one or both cells such that A's efficiency, as one
    of the cells firing B, is increased."

    Modern formulation: Δw_ij = η * f(x_i, x_j, w_ij)

Learning Rules Implemented:
    1. Basic Hebbian: Δw = η * x_i * x_j
    2. Oja's Rule: Δw = η * y * (x - y * w)  [normalized Hebbian]
    3. BCM Rule: Δw = η * y * (y - θ) * x    [threshold-based]
    4. Covariance Rule: Δw = η * (x_i - <x_i>) * (x_j - <x_j>)
    5. STDP: Spike-Timing Dependent Plasticity
    6. Competitive Learning: Winner-take-all with lateral inhibition

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 5.2: Neural Plasticity and Hebbian Mechanisms.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, List, Callable, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

# GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False


class LearningRule(Enum):
    """Available Hebbian learning rules."""
    BASIC_HEBBIAN = "basic"
    OJA = "oja"
    BCM = "bcm"
    COVARIANCE = "covariance"
    STDP = "stdp"
    COMPETITIVE = "competitive"
    INSTAR = "instar"
    OUTSTAR = "outstar"


@dataclass
class HebbianConfig:
    """
    Configuration for Hebbian learning.

    Attributes:
        learning_rate: Base learning rate η
        weight_decay: L2 regularization for weight decay
        weight_bounds: Min/max bounds for weights
        rule: Learning rule to use
        normalize: Whether to normalize weights
        momentum: Momentum factor for weight updates
        sliding_threshold: BCM threshold adaptation rate
    """
    learning_rate: float = 0.01
    weight_decay: float = 0.0001
    weight_bounds: Tuple[float, float] = (-1.0, 1.0)
    rule: LearningRule = LearningRule.OJA
    normalize: bool = True
    momentum: float = 0.0
    sliding_threshold: float = 0.01
    use_gpu: bool = True

    def __post_init__(self):
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")


@dataclass
class SynapticState:
    """
    State of a synaptic connection for STDP.

    Attributes:
        pre_trace: Presynaptic activity trace
        post_trace: Postsynaptic activity trace
        last_pre_spike: Time of last presynaptic spike
        last_post_spike: Time of last postsynaptic spike
        eligibility_trace: Eligibility for learning
    """
    pre_trace: float = 0.0
    post_trace: float = 0.0
    last_pre_spike: float = -np.inf
    last_post_spike: float = -np.inf
    eligibility_trace: float = 0.0


class HebbianLearner:
    """
    Implements Hebbian learning rules for neural weight updates.

    This class provides local learning without backpropagation,
    suitable for online learning in embodied systems.

    The learner maintains weight matrices and applies various
    Hebbian rules based on pre- and post-synaptic activity.

    Attributes:
        config: Learning configuration
        weights: Weight matrix (n_post × n_pre)
        velocity: Momentum accumulator
        threshold: BCM sliding threshold

    Example:
        >>> config = HebbianConfig(rule=LearningRule.OJA)
        >>> learner = HebbianLearner(n_pre=100, n_post=50, config=config)
        >>>
        >>> # Learning iteration
        >>> pre_activity = np.random.randn(100)
        >>> post_activity = learner.forward(pre_activity)
        >>> learner.update(pre_activity, post_activity)

    Mathematical Details:
        Oja's Rule (normalized Hebbian):
        Δw_ij = η * y_j * (x_i - y_j * w_ij)

        This rule extracts principal components while maintaining
        bounded weights through competitive normalization.

        BCM Rule (Bienenstock-Cooper-Munro):
        Δw_ij = η * y_j * (y_j - θ_j) * x_i

        The sliding threshold θ enables metaplasticity:
        Δθ_j = τ * (y_j² - θ_j)
    """

    def __init__(
        self,
        n_pre: int,
        n_post: int,
        config: Optional[HebbianConfig] = None,
        initial_weights: Optional[np.ndarray] = None
    ):
        """
        Initialize Hebbian learner.

        Args:
            n_pre: Number of presynaptic neurons
            n_post: Number of postsynaptic neurons
            config: Learning configuration
            initial_weights: Optional initial weight matrix
        """
        self.n_pre = n_pre
        self.n_post = n_post
        self.config = config or HebbianConfig()
        self.use_gpu = self.config.use_gpu and GPU_AVAILABLE

        # Initialize weights
        if initial_weights is not None:
            self.weights = initial_weights.astype(np.float32)
        else:
            # Xavier initialization
            scale = np.sqrt(2.0 / (n_pre + n_post))
            self.weights = np.random.randn(n_post, n_pre).astype(np.float32) * scale

        # Momentum
        self.velocity = np.zeros_like(self.weights)

        # BCM threshold
        self.threshold = np.ones(n_post, dtype=np.float32) * 0.5

        # STDP state
        self._stdp_state = [
            [SynapticState() for _ in range(n_pre)]
            for _ in range(n_post)
        ]

        # Running statistics for covariance rule
        self._pre_mean = np.zeros(n_pre, dtype=np.float32)
        self._post_mean = np.zeros(n_post, dtype=np.float32)
        self._update_count = 0

        # GPU arrays
        if self.use_gpu:
            self.weights_gpu = cp.asarray(self.weights)

    def forward(self, pre_activity: np.ndarray) -> np.ndarray:
        """
        Compute postsynaptic activity from presynaptic input.

        Args:
            pre_activity: Presynaptic activity vector (n_pre,)

        Returns:
            Postsynaptic activity vector (n_post,)
        """
        if self.use_gpu:
            pre_gpu = cp.asarray(pre_activity)
            post_gpu = cp.dot(self.weights_gpu, pre_gpu)
            return cp.asnumpy(post_gpu)

        return np.dot(self.weights, pre_activity)

    def update(
        self,
        pre_activity: np.ndarray,
        post_activity: np.ndarray,
        reward: float = 1.0,
        time_step: Optional[float] = None
    ) -> np.ndarray:
        """
        Update weights using configured Hebbian rule.

        Args:
            pre_activity: Presynaptic activity (n_pre,)
            post_activity: Postsynaptic activity (n_post,)
            reward: Optional reward signal for modulation
            time_step: Time for STDP (if using)

        Returns:
            Weight change matrix Δw
        """
        rule = self.config.rule

        if rule == LearningRule.BASIC_HEBBIAN:
            delta_w = self._basic_hebbian(pre_activity, post_activity)
        elif rule == LearningRule.OJA:
            delta_w = self._oja_rule(pre_activity, post_activity)
        elif rule == LearningRule.BCM:
            delta_w = self._bcm_rule(pre_activity, post_activity)
        elif rule == LearningRule.COVARIANCE:
            delta_w = self._covariance_rule(pre_activity, post_activity)
        elif rule == LearningRule.STDP:
            if time_step is None:
                time_step = self._update_count * 0.001  # Assume 1ms steps
            delta_w = self._stdp_rule(pre_activity, post_activity, time_step)
        elif rule == LearningRule.COMPETITIVE:
            delta_w = self._competitive_rule(pre_activity, post_activity)
        elif rule == LearningRule.INSTAR:
            delta_w = self._instar_rule(pre_activity, post_activity)
        elif rule == LearningRule.OUTSTAR:
            delta_w = self._outstar_rule(pre_activity, post_activity)
        else:
            raise ValueError(f"Unknown learning rule: {rule}")

        # Apply reward modulation
        delta_w *= reward

        # Apply momentum
        if self.config.momentum > 0:
            self.velocity = (
                self.config.momentum * self.velocity +
                (1 - self.config.momentum) * delta_w
            )
            delta_w = self.velocity

        # Apply weight decay
        if self.config.weight_decay > 0:
            delta_w -= self.config.weight_decay * self.weights

        # Update weights
        self.weights += delta_w

        # Clip to bounds
        self.weights = np.clip(
            self.weights,
            self.config.weight_bounds[0],
            self.config.weight_bounds[1]
        )

        # Normalize if requested
        if self.config.normalize:
            self._normalize_weights()

        # Update GPU copy
        if self.use_gpu:
            self.weights_gpu = cp.asarray(self.weights)

        self._update_count += 1
        return delta_w

    def _basic_hebbian(
        self,
        pre: np.ndarray,
        post: np.ndarray
    ) -> np.ndarray:
        """
        Basic Hebbian rule: Δw_ij = η * y_j * x_i

        This is the simplest form, prone to unbounded growth.
        """
        eta = self.config.learning_rate
        return eta * np.outer(post, pre)

    def _oja_rule(
        self,
        pre: np.ndarray,
        post: np.ndarray
    ) -> np.ndarray:
        """
        Oja's Rule: Δw_ij = η * y_j * (x_i - y_j * w_ij)

        Self-normalizing rule that extracts principal components.
        Weights converge to unit norm.
        """
        eta = self.config.learning_rate

        # Vectorized computation
        # delta_w[j, i] = eta * post[j] * (pre[i] - post[j] * weights[j, i])
        outer = np.outer(post, pre)  # y * x
        decay = np.outer(post ** 2, np.ones(self.n_pre)) * self.weights  # y² * w

        return eta * (outer - decay)

    def _bcm_rule(
        self,
        pre: np.ndarray,
        post: np.ndarray
    ) -> np.ndarray:
        """
        BCM Rule: Δw_ij = η * y_j * (y_j - θ_j) * x_i

        Includes sliding threshold for metaplasticity.
        """
        eta = self.config.learning_rate
        tau = self.config.sliding_threshold

        # Compute weight update
        modulation = post * (post - self.threshold)  # y * (y - θ)
        delta_w = eta * np.outer(modulation, pre)

        # Update sliding threshold
        self.threshold += tau * (post ** 2 - self.threshold)

        return delta_w

    def _covariance_rule(
        self,
        pre: np.ndarray,
        post: np.ndarray
    ) -> np.ndarray:
        """
        Covariance Rule: Δw_ij = η * (x_i - <x_i>) * (y_j - <y_j>)

        Uses running mean for centering, enabling learning of
        correlations rather than just co-activation.
        """
        eta = self.config.learning_rate
        alpha = 0.01  # Running mean decay

        # Update running means
        self._pre_mean = (1 - alpha) * self._pre_mean + alpha * pre
        self._post_mean = (1 - alpha) * self._post_mean + alpha * post

        # Centered activities
        pre_centered = pre - self._pre_mean
        post_centered = post - self._post_mean

        return eta * np.outer(post_centered, pre_centered)

    def _stdp_rule(
        self,
        pre: np.ndarray,
        post: np.ndarray,
        t: float
    ) -> np.ndarray:
        """
        Spike-Timing Dependent Plasticity (STDP).

        Potentiation when pre fires before post (causal).
        Depression when post fires before pre (anti-causal).

        STDP window:
        Δw ∝ A+ * exp(-Δt/τ+) if Δt > 0 (pre before post)
        Δw ∝ -A- * exp(Δt/τ-) if Δt < 0 (post before pre)
        """
        eta = self.config.learning_rate
        tau_plus = 20.0   # ms
        tau_minus = 20.0  # ms
        A_plus = 1.0
        A_minus = 1.05    # Slight depression bias for stability

        delta_w = np.zeros_like(self.weights)

        # Detect spikes (threshold crossing)
        pre_spikes = pre > 0.5
        post_spikes = post > 0.5

        for j in range(self.n_post):
            for i in range(self.n_pre):
                state = self._stdp_state[j][i]

                # Update traces
                dt = 0.001  # Time step
                state.pre_trace *= np.exp(-dt / tau_plus)
                state.post_trace *= np.exp(-dt / tau_minus)

                if pre_spikes[i]:
                    state.pre_trace += 1.0
                    state.last_pre_spike = t
                    # LTD: post trace indicates past post activity
                    delta_w[j, i] -= eta * A_minus * state.post_trace

                if post_spikes[j]:
                    state.post_trace += 1.0
                    state.last_post_spike = t
                    # LTP: pre trace indicates past pre activity
                    delta_w[j, i] += eta * A_plus * state.pre_trace

        return delta_w

    def _competitive_rule(
        self,
        pre: np.ndarray,
        post: np.ndarray
    ) -> np.ndarray:
        """
        Competitive Learning with winner-take-all.

        Only the winning neuron (highest activation) learns.
        Implements lateral inhibition implicitly.
        """
        eta = self.config.learning_rate

        # Find winner
        winner = np.argmax(post)

        # Only winner updates
        delta_w = np.zeros_like(self.weights)
        delta_w[winner] = eta * (pre - self.weights[winner])

        return delta_w

    def _instar_rule(
        self,
        pre: np.ndarray,
        post: np.ndarray
    ) -> np.ndarray:
        """
        Instar Rule: Δw_ij = η * y_j * (x_i - w_ij)

        Learns to recognize input patterns.
        Weights converge to expected input given post activity.
        """
        eta = self.config.learning_rate

        # Each post neuron learns input pattern
        delta_w = np.zeros_like(self.weights)
        for j in range(self.n_post):
            delta_w[j] = eta * post[j] * (pre - self.weights[j])

        return delta_w

    def _outstar_rule(
        self,
        pre: np.ndarray,
        post: np.ndarray
    ) -> np.ndarray:
        """
        Outstar Rule: Δw_ij = η * x_i * (y_j - w_ij)

        Learns to produce output patterns.
        Weights converge to expected output given pre activity.
        """
        eta = self.config.learning_rate

        # Transpose view: weights from pre to post
        delta_w = np.zeros_like(self.weights)
        for i in range(self.n_pre):
            delta_w[:, i] = eta * pre[i] * (post - self.weights[:, i])

        return delta_w

    def _normalize_weights(self) -> None:
        """Normalize weight vectors to unit norm."""
        norms = np.linalg.norm(self.weights, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)  # Avoid division by zero
        self.weights /= norms

    def get_receptive_field(self, neuron_idx: int) -> np.ndarray:
        """
        Get the receptive field (input weights) of a neuron.

        Args:
            neuron_idx: Index of postsynaptic neuron

        Returns:
            Weight vector representing receptive field
        """
        return self.weights[neuron_idx].copy()

    def get_selectivity(self, neuron_idx: int) -> float:
        """
        Compute selectivity of a neuron (sparseness of weights).

        Higher values indicate more selective (sparse) tuning.

        Args:
            neuron_idx: Neuron to analyze

        Returns:
            Selectivity measure in [0, 1]
        """
        w = np.abs(self.weights[neuron_idx])
        w_norm = w / (w.sum() + 1e-8)

        # Gini coefficient as selectivity measure
        n = len(w_norm)
        sorted_w = np.sort(w_norm)
        index = np.arange(1, n + 1)
        gini = (2 * np.sum(index * sorted_w)) / (n * np.sum(sorted_w) + 1e-8) - (n + 1) / n

        return float(gini)

    def save_state(self) -> Dict[str, Any]:
        """Save learner state for persistence."""
        return {
            'weights': self.weights.tolist(),
            'velocity': self.velocity.tolist(),
            'threshold': self.threshold.tolist(),
            'pre_mean': self._pre_mean.tolist(),
            'post_mean': self._post_mean.tolist(),
            'update_count': self._update_count,
            'config': {
                'learning_rate': self.config.learning_rate,
                'weight_decay': self.config.weight_decay,
                'rule': self.config.rule.value,
            }
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        """Load learner state from persistence."""
        self.weights = np.array(state['weights'], dtype=np.float32)
        self.velocity = np.array(state['velocity'], dtype=np.float32)
        self.threshold = np.array(state['threshold'], dtype=np.float32)
        self._pre_mean = np.array(state['pre_mean'], dtype=np.float32)
        self._post_mean = np.array(state['post_mean'], dtype=np.float32)
        self._update_count = state['update_count']

        if self.use_gpu:
            self.weights_gpu = cp.asarray(self.weights)


class MultiLayerHebbian:
    """
    Multi-layer Hebbian network for hierarchical feature learning.

    Each layer uses local Hebbian learning without backpropagation.
    Information flows forward, and each layer extracts progressively
    more abstract features.

    Example:
        >>> layers = [100, 64, 32, 16]  # 100 inputs -> 16 outputs
        >>> network = MultiLayerHebbian(layers)
        >>>
        >>> # Forward pass with learning
        >>> output = network.forward(input_vector, learn=True)
    """

    def __init__(
        self,
        layer_sizes: List[int],
        config: Optional[HebbianConfig] = None
    ):
        """
        Initialize multi-layer network.

        Args:
            layer_sizes: List of layer sizes [input, hidden1, ..., output]
            config: Learning configuration for all layers
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes) - 1

        # Create learners for each layer
        self.learners: List[HebbianLearner] = []
        for i in range(self.num_layers):
            learner = HebbianLearner(
                n_pre=layer_sizes[i],
                n_post=layer_sizes[i + 1],
                config=config
            )
            self.learners.append(learner)

        # Store activations for learning
        self._activations: List[np.ndarray] = []

    def forward(
        self,
        x: np.ndarray,
        learn: bool = True,
        activation: str = "relu"
    ) -> np.ndarray:
        """
        Forward pass through network.

        Args:
            x: Input vector
            learn: Whether to apply Hebbian updates
            activation: Activation function ('relu', 'sigmoid', 'tanh')

        Returns:
            Output activation
        """
        self._activations = [x]

        current = x
        for i, learner in enumerate(self.learners):
            # Linear transformation
            pre = current
            current = learner.forward(current)

            # Activation function
            if activation == "relu":
                current = np.maximum(0, current)
            elif activation == "sigmoid":
                current = 1 / (1 + np.exp(-np.clip(current, -500, 500)))
            elif activation == "tanh":
                current = np.tanh(current)

            self._activations.append(current)

            # Hebbian update
            if learn:
                learner.update(pre, current)

        return current

    def get_layer_weights(self, layer_idx: int) -> np.ndarray:
        """Get weights of a specific layer."""
        return self.learners[layer_idx].weights.copy()
