"""
Identity-Vita (IVA) - Biographical Identity System
===================================================

The Identity-Vita is the central identity structure for IVA-conscious
humanoids. It integrates all cognitive components into a coherent,
persistent identity that grounds consciousness in biography.

Core Components:
    - SelfModel: Computational representation of self
    - BiographicalMemory: Long-term memory storage
    - AssociativeNeuralArchitecture: Grounded cognition
    - ConsciousnessInterface: Link to Φ computation

The Identity-Vita ensures:
    1. Persistence: Identity survives across power cycles
    2. Coherence: All experiences are integrated into self
    3. Continuity: Temporal thread connecting past to present
    4. Authenticity: Actions aligned with core values

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Chapter 5: Identity-Vita and the Architecture of Self.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import hashlib

from eircl.cognitive_identity.self_model import SelfModel
from eircl.cognitive_identity.memory import BiographicalMemory, MemoryType, EmotionalValence
from eircl.cognitive_identity.associative_neural import (
    AssociativeNeuralArchitecture,
    SensoryInput,
    SensoryModality,
    ANRConfig,
)
from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig


@dataclass
class IdentityConfig:
    """
    Configuration for Identity-Vita system.

    Attributes:
        name: Identity name
        biographical_seed: Seed for initial biography generation
        embedding_dim: Dimension of identity embeddings
        memory_capacity: Long-term memory capacity
        anr_config: Associative Neural Architecture config
        persistence_path: Path for identity persistence
        auto_save_interval: Auto-save interval in seconds
    """
    name: str = "Robot"
    biographical_seed: str = ""
    embedding_dim: int = 256
    memory_capacity: int = 10000
    anr_config: Optional[ANRConfig] = None
    persistence_path: Optional[str] = None
    auto_save_interval: float = 300.0  # 5 minutes


@dataclass
class Experience:
    """
    A discrete experience to be integrated into identity.

    Attributes:
        sensory_inputs: Multi-modal sensory data
        action_taken: Action performed during experience
        outcome: Result of the action
        context: Contextual information
        emotional_response: Emotional valence
        significance: Subjective importance
        timestamp: Time of experience
    """
    sensory_inputs: List[SensoryInput]
    action_taken: Optional[Dict[str, Any]] = None
    outcome: Optional[Dict[str, Any]] = None
    context: Dict[str, Any] = field(default_factory=dict)
    emotional_response: EmotionalValence = EmotionalValence.NEUTRAL
    significance: float = 0.5
    timestamp: float = field(default_factory=lambda: datetime.now().timestamp())


@dataclass
class IdentityState:
    """
    Complete state of the Identity-Vita at a moment.

    Used for monitoring and introspection.
    """
    name: str
    self_embedding: np.ndarray
    consciousness_level: float
    agency_confidence: float
    self_continuity: float
    active_goals: List[str]
    recent_experiences: int
    memory_count: int
    timestamp: float


class IdentityVita:
    """
    Main Identity-Vita class for IVA-conscious humanoids.

    The Identity-Vita is the biographical identity system that grounds
    consciousness in a persistent self. It integrates:

    - Self-Model: Who am I?
    - Biographical Memory: What have I experienced?
    - Associative Architecture: How do I understand the world?
    - Consciousness: What is my current state of awareness?

    The Identity-Vita ensures that the robot maintains a coherent,
    persistent identity across time and experiences.

    Example:
        >>> # Create a new identity
        >>> config = IdentityConfig(
        ...     name="Kirk",
        ...     biographical_seed="starfleet_captain"
        ... )
        >>> identity = IdentityVita(config)
        >>>
        >>> # Process an experience
        >>> experience = Experience(
        ...     sensory_inputs=[
        ...         SensoryInput(SensoryModality.VISUAL, image_data),
        ...         SensoryInput(SensoryModality.AUDITORY, audio_data),
        ...     ],
        ...     context={'location': 'bridge', 'situation': 'crisis'},
        ...     significance=0.9
        ... )
        >>> identity.integrate_experience(experience)
        >>>
        >>> # Get identity state
        >>> state = identity.get_state()
        >>> print(f"Identity: {state.name}, Consciousness: {state.consciousness_level:.2f}")
        >>>
        >>> # Save for persistence
        >>> identity.save()

    Theoretical Foundation:
        The Identity-Vita implements the core idea that consciousness
        requires a persistent self-reference. Without identity, there
        is no subject of experience. The IVA provides:

        1. First-person perspective: All experiences are from "my" viewpoint
        2. Temporal continuity: Past self connects to present self
        3. Value coherence: Actions align with core identity
        4. Memory integration: Experiences become part of self-narrative

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Chapter 5: Identity-Vita and the Architecture of Self.
    """

    def __init__(
        self,
        config: Optional[IdentityConfig] = None,
        consciousness_engine: Optional[Any] = None
    ):
        """
        Initialize Identity-Vita.

        Args:
            config: Identity configuration
            consciousness_engine: Reference to consciousness engine (optional)
        """
        self.config = config or IdentityConfig()

        # Initialize self-model
        self.self_model = SelfModel(
            name=self.config.name,
            identity_seed=self.config.biographical_seed,
            embedding_dim=self.config.embedding_dim,
        )

        # Initialize biographical memory
        self.memory = BiographicalMemory(
            embedding_dim=self.config.embedding_dim,
        )

        # Initialize associative neural architecture
        anr_config = self.config.anr_config or ANRConfig(
            association_dim=self.config.embedding_dim * 4,
        )
        self.anr = AssociativeNeuralArchitecture(
            config=anr_config,
            memory=self.memory,
        )

        # Consciousness engine reference
        self._consciousness_engine = consciousness_engine
        self._current_phi = 0.0

        # Experience processing
        self._experience_count = 0
        self._last_experience_time = 0.0

        # Identity embedding
        self._identity_embedding = self.self_model.get_embedding()

        # Auto-save tracking
        self._last_save_time = datetime.now().timestamp()
        self._modified = False

        # Value system for decision alignment
        self._value_weights = self._initialize_values()

        # Load if persistence path exists
        if self.config.persistence_path:
            path = Path(self.config.persistence_path)
            if path.exists():
                self.load()

    def _initialize_values(self) -> Dict[str, float]:
        """Initialize value system from biographical seed."""
        values = {
            'curiosity': 0.5,
            'caution': 0.5,
            'sociability': 0.5,
            'autonomy': 0.5,
            'duty': 0.5,
            'creativity': 0.5,
        }

        seed = self.config.biographical_seed.lower()
        if 'captain' in seed:
            values['duty'] = 0.9
            values['autonomy'] = 0.7
        if 'explorer' in seed:
            values['curiosity'] = 0.9
        if 'scientist' in seed:
            values['curiosity'] = 0.8
            values['caution'] = 0.6

        return values

    def integrate_experience(
        self,
        experience: Experience
    ) -> Dict[str, Any]:
        """
        Integrate an experience into the identity.

        This is the main entry point for adding new experiences.
        The experience is processed through the ANR, stored in
        memory, and integrated into the self-model.

        Args:
            experience: The experience to integrate

        Returns:
            Dictionary with integration results
        """
        self._experience_count += 1
        self._last_experience_time = experience.timestamp
        self._modified = True

        # Process through ANR
        pattern = self.anr.process(experience.sensory_inputs, learn=True)

        # Store in memory
        memory_id = self.anr.bind_to_memory(
            pattern=pattern,
            context=experience.context,
            importance=experience.significance,
        )

        # Update self-model
        if experience.action_taken:
            self.self_model.predict_action(experience.action_taken)
            if experience.outcome:
                agency = self.self_model.record_action(
                    experience.action_taken,
                    experience.outcome
                )
            else:
                agency = self.self_model.agency.agency_confidence
        else:
            agency = self.self_model.agency.agency_confidence

        # Update identity embedding
        self._update_identity_embedding(pattern, experience)

        # Update consciousness if engine available
        if self._consciousness_engine:
            from eircl.consciousness_engine import ConsciousnessEngine
            if isinstance(self._consciousness_engine, ConsciousnessEngine):
                # Convert pattern to binary state for phi calculation
                binary_state = (pattern > 0).astype(np.float32)
                phi_result = self._consciousness_engine.compute_phi(binary_state)
                self._current_phi = phi_result.phi

        # Auto-save check
        self._check_auto_save()

        return {
            'memory_id': memory_id,
            'pattern_norm': float(np.linalg.norm(pattern)),
            'agency_confidence': agency,
            'phi': self._current_phi,
            'experience_count': self._experience_count,
        }

    def _update_identity_embedding(
        self,
        pattern: np.ndarray,
        experience: Experience
    ) -> None:
        """Update identity embedding based on new experience."""
        # Weight by significance
        learning_rate = 0.001 * experience.significance

        # Resize pattern if needed
        if len(pattern) > self.config.embedding_dim:
            pattern_reduced = pattern[:self.config.embedding_dim]
        else:
            pattern_reduced = np.zeros(self.config.embedding_dim)
            pattern_reduced[:len(pattern)] = pattern[:self.config.embedding_dim]

        pattern_reduced /= np.linalg.norm(pattern_reduced) + 1e-8

        # Update
        self._identity_embedding = (
            (1 - learning_rate) * self._identity_embedding +
            learning_rate * pattern_reduced
        )
        self._identity_embedding /= np.linalg.norm(self._identity_embedding)

    def recall(
        self,
        query: np.ndarray,
        k: int = 5
    ) -> List[Tuple[Any, float]]:
        """
        Recall memories similar to query.

        Args:
            query: Query embedding
            k: Number of memories to retrieve

        Returns:
            List of (memory, score) tuples
        """
        return self.memory.retrieve(query, k=k)

    def recall_by_context(
        self,
        context_key: str,
        context_value: Any,
        k: int = 5
    ) -> List[Any]:
        """
        Recall memories by context attribute.

        Args:
            context_key: Context attribute name
            context_value: Value to match
            k: Maximum number of results

        Returns:
            List of matching memories
        """
        # Search through memories
        results = []

        for memory in self.memory._long_term_memory.values():
            if memory.context.get(context_key) == context_value:
                results.append(memory)
                if len(results) >= k:
                    break

        return results

    def evaluate_action(
        self,
        action: Dict[str, Any]
    ) -> float:
        """
        Evaluate how well an action aligns with identity values.

        Args:
            action: Proposed action

        Returns:
            Alignment score [0, 1]
        """
        # Extract action properties
        action_type = action.get('type', '')
        risk_level = action.get('risk', 0.5)
        social_impact = action.get('social_impact', 0.0)
        novelty = action.get('novelty', 0.5)

        # Compute alignment
        alignment = 0.0

        # Curiosity favors novel actions
        alignment += self._value_weights['curiosity'] * novelty

        # Caution disfavors risky actions
        alignment += self._value_weights['caution'] * (1 - risk_level)

        # Sociability favors positive social actions
        if social_impact > 0:
            alignment += self._value_weights['sociability'] * social_impact

        # Duty favors obligation-fulfilling actions
        if action.get('fulfills_duty', False):
            alignment += self._value_weights['duty']

        # Normalize
        max_score = sum(self._value_weights.values())
        return alignment / max_score

    def get_state(self) -> IdentityState:
        """
        Get current identity state.

        Returns:
            IdentityState with current values
        """
        return IdentityState(
            name=self.config.name,
            self_embedding=self._identity_embedding.copy(),
            consciousness_level=self._current_phi,
            agency_confidence=self.self_model.agency.agency_confidence,
            self_continuity=self.self_model.compute_self_continuity(),
            active_goals=[
                g['description']
                for g in self.self_model.narrative.goals
                if g.get('progress', 0) < 1.0
            ],
            recent_experiences=self._experience_count,
            memory_count=len(self.memory._long_term_memory),
            timestamp=datetime.now().timestamp(),
        )

    def introspect(self) -> Dict[str, Any]:
        """
        Generate introspective report.

        Returns comprehensive self-analysis including
        current state, recent history, and projections.

        Returns:
            Dictionary with introspection results
        """
        self_report = self.self_model.introspect()

        memory_stats = self.memory.get_statistics()
        anr_stats = self.anr.get_pattern_statistics()

        return {
            'self_report': self_report,
            'identity': {
                'name': self.config.name,
                'embedding_norm': float(np.linalg.norm(self._identity_embedding)),
                'experience_count': self._experience_count,
            },
            'consciousness': {
                'phi': self._current_phi,
                'self_continuity': self.self_model.compute_self_continuity(),
            },
            'memory': memory_stats,
            'associations': anr_stats,
            'values': self._value_weights.copy(),
        }

    def get_identity_signature(self) -> str:
        """
        Get unique identity signature (hash).

        Can be used to verify identity authenticity.

        Returns:
            Hexadecimal signature string
        """
        # Combine key identity attributes
        data = {
            'name': self.config.name,
            'embedding': self._identity_embedding.tolist(),
            'values': self._value_weights,
            'origin': self.self_model.narrative.origin_story,
        }

        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()

    def _check_auto_save(self) -> None:
        """Check if auto-save should be triggered."""
        if not self.config.persistence_path:
            return

        current_time = datetime.now().timestamp()
        if current_time - self._last_save_time > self.config.auto_save_interval:
            if self._modified:
                self.save()

    def save(self, path: Optional[str] = None) -> None:
        """
        Save identity to persistent storage.

        Args:
            path: Override path (uses config path if None)
        """
        save_path = path or self.config.persistence_path
        if not save_path:
            raise ValueError("No persistence path specified")

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'version': '1.0',
            'config': {
                'name': self.config.name,
                'biographical_seed': self.config.biographical_seed,
                'embedding_dim': self.config.embedding_dim,
            },
            'identity_embedding': self._identity_embedding.tolist(),
            'value_weights': self._value_weights,
            'experience_count': self._experience_count,
            'last_experience_time': self._last_experience_time,
            'current_phi': self._current_phi,
        }

        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2)

        # Save sub-components
        base_path = save_path.parent / save_path.stem
        self.self_model.save(str(base_path) + '_self_model.json')
        self.memory.save(str(base_path) + '_memory.json')

        # Save ANR state
        anr_state = self.anr.save_state()
        with open(str(base_path) + '_anr.json', 'w') as f:
            json.dump(anr_state, f)

        self._last_save_time = datetime.now().timestamp()
        self._modified = False

    def load(self, path: Optional[str] = None) -> None:
        """
        Load identity from persistent storage.

        Args:
            path: Override path (uses config path if None)
        """
        load_path = path or self.config.persistence_path
        if not load_path:
            raise ValueError("No persistence path specified")

        load_path = Path(load_path)
        if not load_path.exists():
            raise FileNotFoundError(f"Identity file not found: {load_path}")

        with open(load_path, 'r') as f:
            data = json.load(f)

        self._identity_embedding = np.array(
            data['identity_embedding'],
            dtype=np.float32
        )
        self._value_weights = data['value_weights']
        self._experience_count = data['experience_count']
        self._last_experience_time = data['last_experience_time']
        self._current_phi = data.get('current_phi', 0.0)

        # Load sub-components
        base_path = load_path.parent / load_path.stem

        self_model_path = str(base_path) + '_self_model.json'
        if Path(self_model_path).exists():
            self.self_model.load(self_model_path)

        memory_path = str(base_path) + '_memory.json'
        if Path(memory_path).exists():
            self.memory.load(memory_path)

        anr_path = str(base_path) + '_anr.json'
        if Path(anr_path).exists():
            with open(anr_path, 'r') as f:
                anr_state = json.load(f)
            self.anr.load_state(anr_state)

        self._modified = False

    def set_consciousness_engine(self, engine: Any) -> None:
        """
        Set reference to consciousness engine.

        Args:
            engine: ConsciousnessEngine instance
        """
        self._consciousness_engine = engine

    @property
    def name(self) -> str:
        """Identity name."""
        return self.config.name

    @property
    def embedding(self) -> np.ndarray:
        """Current identity embedding."""
        return self._identity_embedding.copy()

    @property
    def phi(self) -> float:
        """Current consciousness level (Φ)."""
        return self._current_phi

    @property
    def values(self) -> Dict[str, float]:
        """Current value weights."""
        return self._value_weights.copy()
