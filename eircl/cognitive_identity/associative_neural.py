"""
Associative Neural Architecture (ANR)
=====================================

Implements the Associative Neural Architecture that grounds sensory
inputs directly to Identity-Vita memory streams without backpropagation.

Core Principles:
    - No backpropagation: Uses only local Hebbian learning rules
    - Associative binding: Multi-modal sensory integration
    - Grounded symbols: Meaning emerges from sensorimotor patterns
    - Sparse distributed representations: Robust pattern storage

Architecture:
    1. Sensory Layer: Receives multi-modal sensory input
    2. Association Layer: Binds features across modalities
    3. Memory Interface: Connects to biographical memory
    4. Self-Reference Layer: Links to self-model

Theoretical Foundation:
    The ANR is based on:
    - Hopfield networks for associative memory
    - Sparse coding for efficient representation
    - Cross-modal binding through temporal synchrony
    - Hebbian cell assemblies for concept representation

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 5.5: Associative Neural Architecture for Grounded Cognition.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum

from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig, LearningRule
from eircl.cognitive_identity.memory import BiographicalMemory, MemoryType


class SensoryModality(Enum):
    """Supported sensory modalities."""
    VISUAL = "visual"
    AUDITORY = "auditory"
    TACTILE = "tactile"
    PROPRIOCEPTIVE = "proprioceptive"
    VESTIBULAR = "vestibular"
    INTEROCEPTIVE = "interoceptive"
    LINGUISTIC = "linguistic"


@dataclass
class SensoryInput:
    """
    Multi-modal sensory input to the ANR.

    Attributes:
        modality: Type of sensory input
        data: Raw sensory data
        embedding: Vector representation
        timestamp: Time of input
        attention_weight: Attentional salience
    """
    modality: SensoryModality
    data: np.ndarray
    embedding: Optional[np.ndarray] = None
    timestamp: float = 0.0
    attention_weight: float = 1.0

    def __post_init__(self):
        if self.embedding is None:
            # Simple embedding: use data directly if appropriate dimension
            if len(self.data.shape) == 1:
                self.embedding = self.data.astype(np.float32)
            else:
                # Flatten and normalize
                self.embedding = self.data.flatten().astype(np.float32)
                self.embedding /= np.linalg.norm(self.embedding) + 1e-8


@dataclass
class AssociativePattern:
    """
    A learned associative pattern (cell assembly).

    Represents a stable attractor in the associative layer
    that binds multi-modal features into a coherent concept.

    Attributes:
        id: Unique pattern identifier
        pattern: Activation pattern vector
        modality_contributions: Which modalities contribute
        strength: Pattern stability
        associations: Links to other patterns
        memory_links: Links to biographical memories
    """
    id: str
    pattern: np.ndarray
    modality_contributions: Dict[SensoryModality, float] = field(default_factory=dict)
    strength: float = 1.0
    associations: List[str] = field(default_factory=list)
    memory_links: List[str] = field(default_factory=list)


@dataclass
class ANRConfig:
    """
    Configuration for Associative Neural Architecture.

    Attributes:
        input_dim_per_modality: Dimension of each modality input
        association_dim: Dimension of association layer
        sparsity: Target sparsity of representations
        learning_rate: Hebbian learning rate
        pattern_threshold: Threshold for pattern recognition
        temporal_window: Time window for binding (ms)
    """
    input_dim_per_modality: int = 256
    association_dim: int = 1024
    sparsity: float = 0.05
    learning_rate: float = 0.01
    pattern_threshold: float = 0.7
    temporal_window: float = 50.0  # ms
    use_gpu: bool = True


class AssociativeNeuralArchitecture:
    """
    Main class implementing the Associative Neural Architecture.

    The ANR provides grounded cognition by:
    1. Receiving multi-modal sensory inputs
    2. Creating sparse distributed representations
    3. Binding features through Hebbian association
    4. Linking patterns to biographical memory

    No backpropagation is used - all learning is local and Hebbian.

    Example:
        >>> config = ANRConfig(association_dim=512)
        >>> anr = AssociativeNeuralArchitecture(config)
        >>>
        >>> # Process sensory input
        >>> visual = SensoryInput(SensoryModality.VISUAL, image_features)
        >>> audio = SensoryInput(SensoryModality.AUDITORY, audio_features)
        >>> pattern = anr.process([visual, audio])
        >>>
        >>> # Retrieve associated memories
        >>> memories = anr.retrieve_memories(pattern)

    Architecture Details:
        Input Layer:
            - One sub-layer per modality
            - Competitive learning for feature extraction

        Association Layer:
            - Sparse distributed representation
            - Hebbian binding across modalities
            - Attractor dynamics for pattern completion

        Memory Interface:
            - Bidirectional links to biographical memory
            - Content-addressable retrieval

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 5.5: Associative Neural Architecture.
    """

    def __init__(
        self,
        config: Optional[ANRConfig] = None,
        memory: Optional[BiographicalMemory] = None
    ):
        """
        Initialize the Associative Neural Architecture.

        Args:
            config: Architecture configuration
            memory: Biographical memory to link to
        """
        self.config = config or ANRConfig()
        self.memory = memory or BiographicalMemory(
            embedding_dim=self.config.association_dim
        )

        # Input encoders for each modality
        self._encoders: Dict[SensoryModality, HebbianLearner] = {}
        for modality in SensoryModality:
            self._encoders[modality] = HebbianLearner(
                n_pre=self.config.input_dim_per_modality,
                n_post=self.config.association_dim // 4,
                config=HebbianConfig(
                    learning_rate=self.config.learning_rate,
                    rule=LearningRule.COMPETITIVE,
                    use_gpu=self.config.use_gpu,
                )
            )

        # Association layer (cross-modal binding)
        num_modalities = len(SensoryModality)
        modality_output_dim = self.config.association_dim // 4
        self._association_layer = HebbianLearner(
            n_pre=modality_output_dim * num_modalities,
            n_post=self.config.association_dim,
            config=HebbianConfig(
                learning_rate=self.config.learning_rate,
                rule=LearningRule.OJA,
                use_gpu=self.config.use_gpu,
            )
        )

        # Recurrent connections for attractor dynamics
        self._recurrent = HebbianLearner(
            n_pre=self.config.association_dim,
            n_post=self.config.association_dim,
            config=HebbianConfig(
                learning_rate=self.config.learning_rate * 0.1,
                rule=LearningRule.OJA,
                use_gpu=self.config.use_gpu,
            )
        )

        # Pattern storage
        self._patterns: Dict[str, AssociativePattern] = {}
        self._pattern_counter = 0

        # Temporal binding buffer
        self._temporal_buffer: List[Tuple[SensoryInput, float]] = []

        # Current activation
        self._current_activation = np.zeros(self.config.association_dim)

    def process(
        self,
        inputs: List[SensoryInput],
        learn: bool = True
    ) -> np.ndarray:
        """
        Process multi-modal sensory inputs.

        Creates a unified representation by:
        1. Encoding each modality separately
        2. Binding across modalities in association layer
        3. Applying attractor dynamics for completion

        Args:
            inputs: List of sensory inputs
            learn: Whether to update weights

        Returns:
            Association layer activation (sparse distributed representation)
        """
        # Encode each modality
        encoded = {}
        for inp in inputs:
            # Ensure correct dimension
            embedding = inp.embedding
            if len(embedding) != self.config.input_dim_per_modality:
                # Resize
                if len(embedding) > self.config.input_dim_per_modality:
                    embedding = embedding[:self.config.input_dim_per_modality]
                else:
                    padded = np.zeros(self.config.input_dim_per_modality)
                    padded[:len(embedding)] = embedding
                    embedding = padded

            encoder = self._encoders[inp.modality]
            encoded[inp.modality] = encoder.forward(embedding)

            if learn:
                encoder.update(embedding, encoded[inp.modality])

        # Concatenate modality representations
        modality_output_dim = self.config.association_dim // 4
        concatenated = np.zeros(modality_output_dim * len(SensoryModality))

        for i, modality in enumerate(SensoryModality):
            start = i * modality_output_dim
            end = start + modality_output_dim
            if modality in encoded:
                concatenated[start:end] = encoded[modality]

        # Pass through association layer
        association = self._association_layer.forward(concatenated)

        if learn:
            self._association_layer.update(concatenated, association)

        # Apply sparsity
        association = self._apply_sparsity(association)

        # Recurrent dynamics (pattern completion)
        for _ in range(3):  # A few iterations
            recurrent_input = self._recurrent.forward(association)
            association = 0.7 * association + 0.3 * recurrent_input
            association = self._apply_sparsity(association)

        if learn:
            self._recurrent.update(association, association)

        self._current_activation = association

        return association

    def _apply_sparsity(self, activation: np.ndarray) -> np.ndarray:
        """
        Apply k-winners-take-all sparsity.

        Keeps only top k% of activations.
        """
        k = int(len(activation) * self.config.sparsity)
        k = max(k, 1)

        # Find threshold
        sorted_act = np.sort(activation)[::-1]
        threshold = sorted_act[k - 1]

        # Apply threshold
        sparse = activation.copy()
        sparse[sparse < threshold] = 0

        return sparse

    def bind_to_memory(
        self,
        pattern: np.ndarray,
        context: Optional[Dict[str, Any]] = None,
        importance: float = 0.5
    ) -> str:
        """
        Bind current pattern to biographical memory.

        Creates a new memory trace linked to the associative pattern.

        Args:
            pattern: Association layer activation
            context: Contextual information
            importance: Memory importance

        Returns:
            Memory ID
        """
        memory_id = self.memory.store(
            content=pattern,
            memory_type=MemoryType.EPISODIC,
            context=context,
            importance=importance,
        )

        # Create or update associative pattern
        pattern_id = self._store_pattern(pattern)
        self._patterns[pattern_id].memory_links.append(memory_id)

        return memory_id

    def _store_pattern(self, pattern: np.ndarray) -> str:
        """
        Store a new associative pattern.

        Checks for similar existing patterns first.
        """
        # Check for similar existing pattern
        for pid, existing in self._patterns.items():
            similarity = np.dot(pattern, existing.pattern)
            if similarity > self.config.pattern_threshold:
                # Merge with existing
                existing.pattern = 0.9 * existing.pattern + 0.1 * pattern
                existing.pattern /= np.linalg.norm(existing.pattern)
                existing.strength += 0.1
                return pid

        # Create new pattern
        self._pattern_counter += 1
        pattern_id = f"pattern_{self._pattern_counter}"

        self._patterns[pattern_id] = AssociativePattern(
            id=pattern_id,
            pattern=pattern / (np.linalg.norm(pattern) + 1e-8),
            strength=1.0,
        )

        return pattern_id

    def retrieve_by_pattern(
        self,
        query_pattern: np.ndarray,
        k: int = 5
    ) -> List[Tuple[AssociativePattern, float]]:
        """
        Retrieve patterns similar to query.

        Args:
            query_pattern: Query activation pattern
            k: Number of results

        Returns:
            List of (pattern, similarity) tuples
        """
        if not self._patterns:
            return []

        results = []
        query_norm = query_pattern / (np.linalg.norm(query_pattern) + 1e-8)

        for pattern in self._patterns.values():
            similarity = np.dot(query_norm, pattern.pattern)
            results.append((pattern, similarity))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]

    def retrieve_memories(
        self,
        pattern: np.ndarray,
        k: int = 5
    ) -> List[Tuple[Any, float]]:
        """
        Retrieve memories associated with pattern.

        Args:
            pattern: Activation pattern
            k: Number of results

        Returns:
            List of (memory, score) tuples
        """
        return self.memory.retrieve(pattern, k=k)

    def complete_pattern(
        self,
        partial: np.ndarray,
        iterations: int = 10
    ) -> np.ndarray:
        """
        Complete a partial pattern using attractor dynamics.

        Given a partial activation, iterates recurrent dynamics
        to settle into a stored attractor.

        Args:
            partial: Partial activation pattern
            iterations: Number of recurrent iterations

        Returns:
            Completed pattern
        """
        pattern = partial.copy()

        for _ in range(iterations):
            # Recurrent update
            recurrent_input = self._recurrent.forward(pattern)
            pattern = 0.5 * pattern + 0.5 * recurrent_input

            # Apply sparsity
            pattern = self._apply_sparsity(pattern)

            # Check for convergence to stored pattern
            for stored in self._patterns.values():
                similarity = np.dot(pattern, stored.pattern)
                if similarity > 0.9:
                    return stored.pattern

        return pattern

    def associate_patterns(
        self,
        pattern_id1: str,
        pattern_id2: str,
        strength: float = 1.0
    ) -> None:
        """
        Create association between two patterns.

        Args:
            pattern_id1: First pattern ID
            pattern_id2: Second pattern ID
            strength: Association strength
        """
        if pattern_id1 in self._patterns and pattern_id2 in self._patterns:
            p1 = self._patterns[pattern_id1]
            p2 = self._patterns[pattern_id2]

            if pattern_id2 not in p1.associations:
                p1.associations.append(pattern_id2)
            if pattern_id1 not in p2.associations:
                p2.associations.append(pattern_id1)

            # Strengthen recurrent connection between patterns
            # Hebbian update: strengthen connection between active patterns
            combined = p1.pattern + p2.pattern
            self._recurrent.update(p1.pattern, combined * strength)
            self._recurrent.update(p2.pattern, combined * strength)

    def get_activation(self) -> np.ndarray:
        """Get current association layer activation."""
        return self._current_activation.copy()

    def get_pattern_statistics(self) -> Dict[str, Any]:
        """Get statistics about stored patterns."""
        if not self._patterns:
            return {
                'num_patterns': 0,
                'avg_strength': 0,
                'total_associations': 0,
                'total_memory_links': 0,
            }

        strengths = [p.strength for p in self._patterns.values()]
        associations = sum(len(p.associations) for p in self._patterns.values())
        memory_links = sum(len(p.memory_links) for p in self._patterns.values())

        return {
            'num_patterns': len(self._patterns),
            'avg_strength': np.mean(strengths),
            'max_strength': np.max(strengths),
            'min_strength': np.min(strengths),
            'total_associations': associations,
            'total_memory_links': memory_links,
        }

    def save_state(self) -> Dict[str, Any]:
        """Save ANR state for persistence."""
        return {
            'patterns': {
                pid: {
                    'id': p.id,
                    'pattern': p.pattern.tolist(),
                    'modality_contributions': {
                        k.value: v for k, v in p.modality_contributions.items()
                    },
                    'strength': p.strength,
                    'associations': p.associations,
                    'memory_links': p.memory_links,
                }
                for pid, p in self._patterns.items()
            },
            'pattern_counter': self._pattern_counter,
            'encoders': {
                m.value: e.save_state()
                for m, e in self._encoders.items()
            },
            'association_layer': self._association_layer.save_state(),
            'recurrent': self._recurrent.save_state(),
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        """Load ANR state from persistence."""
        # Restore patterns
        self._patterns = {}
        for pid, pdata in state['patterns'].items():
            self._patterns[pid] = AssociativePattern(
                id=pdata['id'],
                pattern=np.array(pdata['pattern'], dtype=np.float32),
                modality_contributions={
                    SensoryModality(k): v
                    for k, v in pdata['modality_contributions'].items()
                },
                strength=pdata['strength'],
                associations=pdata['associations'],
                memory_links=pdata['memory_links'],
            )

        self._pattern_counter = state['pattern_counter']

        # Restore network weights
        for modality in SensoryModality:
            if modality.value in state['encoders']:
                self._encoders[modality].load_state(state['encoders'][modality.value])

        self._association_layer.load_state(state['association_layer'])
        self._recurrent.load_state(state['recurrent'])
