"""
Integrated Information Calculator - High-Level IIT Interface
=============================================================

Provides a unified interface for computing integrated information
metrics across multiple IIT versions and configurations.

This module integrates:
- TPM generation and validation
- MIP search algorithms
- Φ calculation with various distance metrics
- Concept and constellation analysis

Theoretical Background:
    Integrated Information Theory (IIT) proposes that consciousness
    corresponds to a maximum of integrated information (Φ^max).

    Key quantities:
    - Φ (phi): Integrated information of the whole system
    - φ (small phi): Integrated information of individual concepts
    - Concept: A mechanism in a state with Φ > 0
    - Constellation: Set of all concepts forming the conscious experience

Reference:
    Tononi, G. (2015). Integrated information theory.
    Scholarpedia, 10(1), 4164.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import warnings

from eircl.consciousness_engine.tpm import (
    TransitionProbabilityMatrix,
    TPMConfig,
    ConnectionMatrix
)
from eircl.consciousness_engine.mip import (
    MinimumInformationPartition,
    Partition,
    MIPResult,
    PartitionMethod
)
from eircl.consciousness_engine.phi_calculator import (
    PhiCalculator,
    PhiComponents,
    SystemState,
    DistanceMetric
)

# GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False


class IITVersion(Enum):
    """Supported IIT versions."""
    IIT_3_0 = "3.0"
    IIT_4_0 = "4.0"


@dataclass
class Concept:
    """
    A concept (mechanism) in IIT.

    A concept is a mechanism (subset of elements) in a state that has
    irreducible cause-effect power (φ > 0).

    Attributes:
        mechanism: Indices of elements in the mechanism
        state: State of the mechanism
        phi: Integrated information of this concept
        cause: Cause repertoire (probability over past)
        effect: Effect repertoire (probability over future)
        cause_purview: Elements constrained in the cause
        effect_purview: Elements constrained in the effect
    """
    mechanism: Tuple[int, ...]
    state: Tuple[int, ...]
    phi: float
    cause: np.ndarray
    effect: np.ndarray
    cause_purview: Tuple[int, ...] = field(default_factory=tuple)
    effect_purview: Tuple[int, ...] = field(default_factory=tuple)

    def __repr__(self) -> str:
        return f"Concept(mechanism={self.mechanism}, φ={self.phi:.4f})"


@dataclass
class Constellation:
    """
    A constellation of concepts representing a conscious experience.

    The constellation is the set of all concepts (mechanisms with φ > 0)
    that together form the structure of an experience.

    Attributes:
        concepts: List of concepts in the constellation
        phi_structure: Φ of the entire structure (system Φ)
        state: System state for this constellation
    """
    concepts: List[Concept]
    phi_structure: float
    state: Tuple[int, ...]

    @property
    def num_concepts(self) -> int:
        """Number of concepts in constellation."""
        return len(self.concepts)

    @property
    def total_phi(self) -> float:
        """Sum of φ across all concepts."""
        return sum(c.phi for c in self.concepts)

    def get_strongest_concept(self) -> Optional[Concept]:
        """Return the concept with highest φ."""
        if not self.concepts:
            return None
        return max(self.concepts, key=lambda c: c.phi)


@dataclass
class IITResult:
    """
    Complete result of IIT analysis.

    Contains all computed quantities including Φ, concepts,
    and constellation structure.
    """
    phi: float
    phi_components: PhiComponents
    constellation: Constellation
    mip: MIPResult
    version: IITVersion
    computation_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class IntegratedInformationCalculator:
    """
    High-level calculator for Integrated Information Theory analysis.

    This class provides a unified interface for:
    1. Building system models from connectivity
    2. Computing Φ for any system state
    3. Analyzing concept structure and constellations
    4. Comparing IIT versions and metrics

    The calculator automatically selects optimal algorithms based on
    system size and available hardware (GPU).

    Attributes:
        n: Number of system elements
        tpm: Transition probability matrix
        version: IIT version to use
        use_gpu: Enable GPU acceleration
        phi_calculator: Internal Φ calculator

    Example:
        >>> # Create a simple 4-element system
        >>> conn = ConnectionMatrix.random(n=4, density=0.5)
        >>> calc = IntegratedInformationCalculator.from_connectivity(conn)
        >>>
        >>> # Compute Φ for a specific state
        >>> state = np.array([1, 0, 1, 0])
        >>> result = calc.compute(state)
        >>> print(f"Φ = {result.phi:.4f}")
        >>>
        >>> # Analyze concept structure
        >>> constellation = calc.compute_constellation(state)
        >>> print(f"Number of concepts: {constellation.num_concepts}")

    Mathematical Details:
        For IIT 4.0, the calculator computes:

        1. System Φ:
           Φ = φ(MIP) = min(φ_cause(MIP), φ_effect(MIP))

        2. Concept φ for each mechanism M in state s:
           φ(M, s) = min(φ_cause(M, s), φ_effect(M, s))

        3. Constellation C(s) = {(M, φ, q) : φ(M, s) > 0}
           where q is the quale (cause-effect structure)
    """

    def __init__(
        self,
        tpm: np.ndarray,
        n: int,
        version: IITVersion = IITVersion.IIT_4_0,
        distance_metric: DistanceMetric = DistanceMetric.EMD,
        use_gpu: bool = True,
        mip_method: PartitionMethod = PartitionMethod.EXACT
    ):
        """
        Initialize the IIT calculator.

        Args:
            tpm: Transition probability matrix (state-by-node format)
            n: Number of binary elements
            version: IIT version to use
            distance_metric: Metric for comparing distributions
            use_gpu: Enable GPU acceleration
            mip_method: Algorithm for MIP search
        """
        self.n = n
        self.num_states = 2 ** n
        self.version = version
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.mip_method = mip_method

        # Store TPM
        self.tpm = tpm.astype(np.float32)

        # Initialize Φ calculator
        self.phi_calculator = PhiCalculator(
            tpm=tpm,
            n=n,
            distance_metric=distance_metric,
            use_gpu=use_gpu
        )

        # GPU arrays
        if self.use_gpu:
            self.tpm_gpu = cp.asarray(self.tpm)

    @classmethod
    def from_connectivity(
        cls,
        connection_matrix: ConnectionMatrix,
        noise_level: float = 0.0,
        **kwargs
    ) -> 'IntegratedInformationCalculator':
        """
        Create calculator from a connectivity matrix.

        Args:
            connection_matrix: Defines causal relationships
            noise_level: Probabilistic noise in transitions
            **kwargs: Additional arguments for constructor

        Returns:
            Configured IntegratedInformationCalculator

        Example:
            >>> conn = ConnectionMatrix.random(n=5, density=0.4)
            >>> calc = IntegratedInformationCalculator.from_connectivity(conn)
        """
        n = connection_matrix.weights.shape[0]
        config = TPMConfig(
            num_elements=n,
            noise_level=noise_level,
            use_gpu=kwargs.get('use_gpu', True),
            state_by_node=True
        )

        tpm_generator = TransitionProbabilityMatrix(config, connection_matrix)
        tpm = tpm_generator.generate()

        return cls(tpm=tpm, n=n, **kwargs)

    @classmethod
    def from_tpm(
        cls,
        tpm: np.ndarray,
        **kwargs
    ) -> 'IntegratedInformationCalculator':
        """
        Create calculator from a pre-computed TPM.

        Args:
            tpm: Transition probability matrix
            **kwargs: Additional arguments

        Returns:
            Configured calculator
        """
        n = tpm.shape[1]  # Number of elements from state-by-node TPM
        return cls(tpm=tpm, n=n, **kwargs)

    def compute(self, state: np.ndarray) -> IITResult:
        """
        Compute integrated information for a given system state.

        This is the main entry point for IIT analysis.

        Args:
            state: Binary state vector of length n

        Returns:
            IITResult containing Φ and related quantities
        """
        import time
        start_time = time.time()

        # Convert to SystemState
        system_state = SystemState(state=state.astype(np.float32))

        # Compute Φ components
        phi_components = self.phi_calculator.compute(system_state)

        # Find MIP
        mip_result = self._find_mip(system_state)

        # Compute constellation
        constellation = self.compute_constellation(state)

        computation_time = time.time() - start_time

        return IITResult(
            phi=phi_components.phi,
            phi_components=phi_components,
            constellation=constellation,
            mip=mip_result,
            version=self.version,
            computation_time=computation_time
        )

    def _find_mip(self, state: SystemState) -> MIPResult:
        """
        Find the Minimum Information Partition for a state.

        Args:
            state: Current system state

        Returns:
            MIPResult with the optimal partition
        """
        def phi_evaluator(partition: Partition) -> float:
            """Evaluate φ for a partition."""
            # This is a simplified evaluator
            # Full implementation would compute actual integrated information
            part1 = list(partition.part1)
            part2 = list(partition.part2)

            # Compute marginal information for each part
            info1 = self._compute_partition_info(state, part1)
            info2 = self._compute_partition_info(state, part2)

            return info1 + info2

        mip_searcher = MinimumInformationPartition(
            n=self.n,
            phi_evaluator=phi_evaluator,
            method=self.mip_method,
            use_gpu=self.use_gpu
        )

        return mip_searcher.search()

    def _compute_partition_info(
        self,
        state: SystemState,
        elements: List[int]
    ) -> float:
        """Compute information for a partition subset."""
        if not elements:
            return 0.0

        # Simplified: use entropy of marginal distribution
        n_sub = len(elements)
        marginal = np.zeros(2 ** n_sub)

        for idx in range(2 ** n_sub):
            prob = 1.0
            for i, e in enumerate(elements):
                p_on = self.tpm[state.index, e]
                bit = (idx >> i) & 1
                prob *= p_on if bit else (1 - p_on)
            marginal[idx] = prob

        # Entropy
        marginal = np.clip(marginal, 1e-10, 1)
        entropy = -np.sum(marginal * np.log2(marginal))

        return entropy

    def compute_constellation(self, state: np.ndarray) -> Constellation:
        """
        Compute the constellation of concepts for a system state.

        Identifies all mechanisms (subsets of elements) that have
        irreducible cause-effect power (φ > 0).

        Args:
            state: Binary state vector

        Returns:
            Constellation containing all concepts
        """
        from itertools import combinations

        state_tuple = tuple(state.astype(int))
        concepts = []

        # Iterate over all possible mechanisms (non-empty subsets)
        for size in range(1, self.n + 1):
            for mechanism in combinations(range(self.n), size):
                concept = self._compute_concept(state, mechanism)
                if concept is not None and concept.phi > 0:
                    concepts.append(concept)

        # Compute system Φ
        system_state = SystemState(state=state.astype(np.float32))
        phi_result = self.phi_calculator.compute(system_state)

        return Constellation(
            concepts=concepts,
            phi_structure=phi_result.phi,
            state=state_tuple
        )

    def _compute_concept(
        self,
        state: np.ndarray,
        mechanism: Tuple[int, ...]
    ) -> Optional[Concept]:
        """
        Compute a single concept (mechanism in a state).

        Args:
            state: System state
            mechanism: Tuple of element indices

        Returns:
            Concept if φ > 0, None otherwise
        """
        mechanism_state = tuple(int(state[i]) for i in mechanism)

        # Compute cause and effect repertoires for mechanism
        cause_repertoire = self._mechanism_cause_repertoire(state, mechanism)
        effect_repertoire = self._mechanism_effect_repertoire(state, mechanism)

        # Compute φ for this mechanism
        phi = self._compute_mechanism_phi(
            state, mechanism, cause_repertoire, effect_repertoire
        )

        if phi <= 0:
            return None

        return Concept(
            mechanism=mechanism,
            state=mechanism_state,
            phi=phi,
            cause=cause_repertoire,
            effect=effect_repertoire,
            cause_purview=mechanism,  # Simplified
            effect_purview=mechanism
        )

    def _mechanism_cause_repertoire(
        self,
        state: np.ndarray,
        mechanism: Tuple[int, ...]
    ) -> np.ndarray:
        """Compute cause repertoire for a mechanism."""
        state_idx = int(sum(int(state[i]) << i for i in range(self.n)))
        n_mech = len(mechanism)
        num_mech_states = 2 ** n_mech

        repertoire = np.zeros(num_mech_states, dtype=np.float32)

        # Marginalize over non-mechanism elements
        for past_idx in range(self.num_states):
            # Transition probability
            trans_prob = 1.0
            for i in range(self.n):
                p_on = self.tpm[past_idx, i]
                if state[i]:
                    trans_prob *= p_on
                else:
                    trans_prob *= (1 - p_on)

            # Extract mechanism state from past
            mech_past_idx = sum(
                ((past_idx >> m) & 1) << i for i, m in enumerate(mechanism)
            )
            repertoire[mech_past_idx] += trans_prob

        # Normalize
        total = repertoire.sum()
        if total > 1e-10:
            repertoire /= total
        else:
            repertoire = np.ones(num_mech_states) / num_mech_states

        return repertoire

    def _mechanism_effect_repertoire(
        self,
        state: np.ndarray,
        mechanism: Tuple[int, ...]
    ) -> np.ndarray:
        """Compute effect repertoire for a mechanism."""
        state_idx = int(sum(int(state[i]) << i for i in range(self.n)))
        n_mech = len(mechanism)
        num_mech_states = 2 ** n_mech

        repertoire = np.zeros(num_mech_states, dtype=np.float32)

        # Get transition probabilities from current state
        for mech_future_idx in range(num_mech_states):
            prob = 1.0
            for i, m in enumerate(mechanism):
                p_on = self.tpm[state_idx, m]
                bit = (mech_future_idx >> i) & 1
                prob *= p_on if bit else (1 - p_on)
            repertoire[mech_future_idx] = prob

        return repertoire

    def _compute_mechanism_phi(
        self,
        state: np.ndarray,
        mechanism: Tuple[int, ...],
        cause: np.ndarray,
        effect: np.ndarray
    ) -> float:
        """Compute φ for a mechanism (simplified)."""
        n_mech = len(mechanism)
        if n_mech <= 1:
            return 0.0  # Single elements have no integration

        # Unconstrained distribution
        unconstrained = np.ones(2 ** n_mech) / (2 ** n_mech)

        # Information as distance from unconstrained
        cause_info = np.sum(np.abs(cause - unconstrained)) / 2
        effect_info = np.sum(np.abs(effect - unconstrained)) / 2

        return min(cause_info, effect_info)

    def compute_all_states(self) -> Dict[int, IITResult]:
        """
        Compute IIT analysis for all possible system states.

        Returns:
            Dictionary mapping state index to IITResult
        """
        results = {}

        for state_idx in range(self.num_states):
            state = np.array([
                (state_idx >> i) & 1 for i in range(self.n)
            ], dtype=np.float32)
            results[state_idx] = self.compute(state)

        return results

    def find_max_phi_state(self) -> Tuple[np.ndarray, float]:
        """
        Find the state with maximum Φ.

        Returns:
            Tuple of (optimal_state, max_phi)
        """
        best_state = None
        max_phi = -1

        for state_idx in range(self.num_states):
            state = np.array([
                (state_idx >> i) & 1 for i in range(self.n)
            ], dtype=np.float32)

            system_state = SystemState(state=state)
            phi = self.phi_calculator.compute(system_state).phi

            if phi > max_phi:
                max_phi = phi
                best_state = state

        return best_state, max_phi

    def compare_versions(
        self,
        state: np.ndarray
    ) -> Dict[str, IITResult]:
        """
        Compare results across IIT versions.

        Args:
            state: System state to analyze

        Returns:
            Dictionary with results for each IIT version
        """
        results = {}

        for version in IITVersion:
            self.version = version
            results[version.value] = self.compute(state)

        return results


def create_example_system(
    name: str = "iit_basic"
) -> IntegratedInformationCalculator:
    """
    Create example systems for testing and demonstration.

    Available systems:
        - 'iit_basic': Simple 4-element system from IIT examples
        - 'modular': Modular system with clear subdivision
        - 'integrated': Highly integrated system
        - 'random': Random connectivity

    Args:
        name: Name of example system

    Returns:
        Configured IntegratedInformationCalculator
    """
    if name == "iit_basic":
        # Classic IIT example: 4 elements with specific connectivity
        n = 4
        weights = np.array([
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 0, 0, 0]
        ], dtype=np.float32)
        conn = ConnectionMatrix(weights, threshold=np.zeros(n) + 0.5)

    elif name == "modular":
        # Two weakly connected modules
        n = 6
        weights = np.zeros((n, n), dtype=np.float32)
        # Module 1: elements 0, 1, 2
        weights[0, 1] = weights[1, 2] = weights[2, 0] = 1.0
        # Module 2: elements 3, 4, 5
        weights[3, 4] = weights[4, 5] = weights[5, 3] = 1.0
        # Weak inter-module connection
        weights[0, 3] = weights[3, 0] = 0.1
        conn = ConnectionMatrix(weights, threshold=np.zeros(n) + 0.3)

    elif name == "integrated":
        # Fully connected system
        n = 5
        weights = np.ones((n, n), dtype=np.float32) * 0.5
        np.fill_diagonal(weights, 0)
        conn = ConnectionMatrix(weights, threshold=np.zeros(n) + 0.3)

    elif name == "random":
        conn = ConnectionMatrix.random(n=6, density=0.4, seed=42)

    else:
        raise ValueError(f"Unknown example: {name}")

    return IntegratedInformationCalculator.from_connectivity(conn)
