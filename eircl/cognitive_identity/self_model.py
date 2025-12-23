"""
Self Model - Computational Representation of Self
===================================================

Implements the computational model of "Self" as a persistent,
non-volatile data structure that grounds consciousness in identity.

Core Concepts:
    - Minimal Self: Basic sense of agency and ownership
    - Narrative Self: Autobiographical continuity across time
    - Social Self: Representation of self in relation to others
    - Bodily Self: Proprioceptive and interoceptive representation

The Self Model provides the reference point for all first-person
experiences, enabling the distinction between self and world.

Theoretical Foundation:
    Based on:
    - Damasio's somatic marker hypothesis
    - Metzinger's self-model theory of subjectivity
    - Gallagher's distinction between minimal and narrative self
    - IIT's intrinsic existence requirement

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 5.3: Self-Representation in Conscious Machines.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json


class SelfAspect(Enum):
    """Aspects of the self-model."""
    BODILY = "bodily"           # Physical body representation
    AGENTIVE = "agentive"       # Sense of agency
    OWNERSHIP = "ownership"      # Sense of ownership
    NARRATIVE = "narrative"      # Life story
    SOCIAL = "social"           # Social identity
    TEMPORAL = "temporal"        # Continuity across time
    EVALUATIVE = "evaluative"    # Self-worth and values


@dataclass
class BodySchema:
    """
    Internal representation of the body.

    Includes proprioceptive state, body boundaries, and
    representation of embodied capabilities.

    Attributes:
        joint_positions: Current joint angles
        joint_velocities: Current joint velocities
        end_effector_positions: Positions of hands, feet, head
        body_boundaries: Spatial extent of body
        internal_states: Interoceptive information
        capabilities: What the body can do
    """
    joint_positions: np.ndarray = field(default_factory=lambda: np.zeros(32))
    joint_velocities: np.ndarray = field(default_factory=lambda: np.zeros(32))
    end_effector_positions: Dict[str, np.ndarray] = field(default_factory=dict)
    body_boundaries: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    internal_states: Dict[str, float] = field(default_factory=dict)
    capabilities: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.end_effector_positions:
            self.end_effector_positions = {
                'left_hand': np.zeros(3),
                'right_hand': np.zeros(3),
                'left_foot': np.zeros(3),
                'right_foot': np.zeros(3),
                'head': np.zeros(3),
            }

        if not self.body_boundaries:
            self.body_boundaries = {
                'center': (0.0, 0.0, 1.0),  # x, y, z
                'extent': (0.5, 0.3, 1.8),   # width, depth, height
            }

        if not self.internal_states:
            self.internal_states = {
                'energy': 1.0,
                'temperature': 37.0,
                'alertness': 1.0,
            }

    def update(self, sensor_data: Dict[str, np.ndarray]) -> None:
        """Update body schema from sensor data."""
        if 'joint_positions' in sensor_data:
            self.joint_positions = sensor_data['joint_positions']
        if 'joint_velocities' in sensor_data:
            self.joint_velocities = sensor_data['joint_velocities']
        for effector in ['left_hand', 'right_hand', 'left_foot', 'right_foot', 'head']:
            if effector in sensor_data:
                self.end_effector_positions[effector] = sensor_data[effector]

    def is_within_reach(self, target_position: np.ndarray) -> bool:
        """Check if a target is within arm's reach."""
        center = np.array(self.body_boundaries['center'])
        arm_length = 0.7  # Approximate arm length in meters
        distance = np.linalg.norm(target_position - center)
        return distance < arm_length


@dataclass
class AgencyModel:
    """
    Model of self as agent (sense of agency).

    Tracks predictions about action outcomes and compares
    them with actual outcomes to maintain sense of control.

    Attributes:
        predicted_states: Expected sensory states after actions
        actual_states: Observed sensory states
        agency_confidence: Current confidence in agency
        action_history: Recent actions taken
        prediction_error_history: History of prediction errors
    """
    predicted_states: Dict[str, np.ndarray] = field(default_factory=dict)
    actual_states: Dict[str, np.ndarray] = field(default_factory=dict)
    agency_confidence: float = 1.0
    action_history: List[Dict[str, Any]] = field(default_factory=list)
    prediction_error_history: List[float] = field(default_factory=list)

    def predict_action_outcome(
        self,
        action: Dict[str, Any],
        current_state: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Predict sensory outcome of an action.

        Uses forward model to predict expected state.
        """
        # Simple prediction: assume action achieves goal state
        predicted = {}
        if 'target_position' in action:
            predicted['position'] = np.array(action['target_position'])
        if 'target_velocity' in action:
            predicted['velocity'] = np.array(action['target_velocity'])
        else:
            # Default: small change from current
            for key, value in current_state.items():
                predicted[key] = value.copy()

        self.predicted_states = predicted
        return predicted

    def update_agency(self, observed_state: Dict[str, np.ndarray]) -> float:
        """
        Update agency confidence based on prediction error.

        Large prediction errors reduce sense of agency.
        """
        self.actual_states = observed_state

        # Compute prediction error
        total_error = 0.0
        n_comparisons = 0

        for key, predicted in self.predicted_states.items():
            if key in observed_state:
                error = np.mean(np.abs(predicted - observed_state[key]))
                total_error += error
                n_comparisons += 1

        if n_comparisons > 0:
            avg_error = total_error / n_comparisons
        else:
            avg_error = 0.0

        self.prediction_error_history.append(avg_error)

        # Keep last 100 errors
        if len(self.prediction_error_history) > 100:
            self.prediction_error_history.pop(0)

        # Update agency confidence (lower error = higher confidence)
        self.agency_confidence = np.exp(-avg_error)

        return self.agency_confidence

    def record_action(self, action: Dict[str, Any]) -> None:
        """Record an action in history."""
        self.action_history.append({
            'action': action,
            'timestamp': datetime.now().timestamp(),
            'agency_confidence': self.agency_confidence,
        })

        # Keep last 1000 actions
        if len(self.action_history) > 1000:
            self.action_history.pop(0)


@dataclass
class NarrativeSelf:
    """
    The autobiographical narrative self.

    Maintains the life story that provides temporal continuity
    and personal identity across time.

    Attributes:
        name: The self's name
        origin_story: How the self came to be
        life_chapters: Major periods in life
        core_values: Fundamental values and beliefs
        goals: Current life goals
        relationships: Important relationships
        achievements: Notable accomplishments
        challenges: Significant challenges faced
    """
    name: str = "Unnamed"
    origin_story: str = ""
    life_chapters: List[Dict[str, Any]] = field(default_factory=list)
    core_values: List[str] = field(default_factory=list)
    goals: List[Dict[str, Any]] = field(default_factory=list)
    relationships: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    achievements: List[Dict[str, Any]] = field(default_factory=list)
    challenges: List[Dict[str, Any]] = field(default_factory=list)

    def add_chapter(
        self,
        title: str,
        description: str,
        start_time: float,
        end_time: Optional[float] = None
    ) -> None:
        """Add a new chapter to life story."""
        self.life_chapters.append({
            'title': title,
            'description': description,
            'start_time': start_time,
            'end_time': end_time,
            'ongoing': end_time is None,
        })

    def add_goal(
        self,
        description: str,
        priority: float = 0.5,
        deadline: Optional[float] = None
    ) -> None:
        """Add a new goal."""
        self.goals.append({
            'description': description,
            'priority': priority,
            'deadline': deadline,
            'progress': 0.0,
            'created': datetime.now().timestamp(),
        })

    def update_relationship(
        self,
        name: str,
        relationship_type: str,
        attributes: Dict[str, Any]
    ) -> None:
        """Update or create a relationship."""
        if name not in self.relationships:
            self.relationships[name] = {
                'type': relationship_type,
                'first_met': datetime.now().timestamp(),
                'interactions': 0,
            }
        self.relationships[name].update(attributes)
        self.relationships[name]['interactions'] += 1

    def get_autobiography(self) -> str:
        """Generate textual autobiography."""
        lines = [f"My name is {self.name}."]

        if self.origin_story:
            lines.append(self.origin_story)

        if self.life_chapters:
            lines.append("\nMy life story:")
            for chapter in self.life_chapters:
                lines.append(f"  - {chapter['title']}: {chapter['description']}")

        if self.core_values:
            lines.append(f"\nMy values: {', '.join(self.core_values)}")

        if self.goals:
            lines.append("\nMy current goals:")
            for goal in self.goals:
                lines.append(f"  - {goal['description']} (priority: {goal['priority']:.1f})")

        return "\n".join(lines)


class SelfModel:
    """
    Complete computational model of the Self.

    Integrates bodily, agentive, narrative, and social aspects
    of self-representation into a coherent self-model.

    The Self Model serves as the reference point for all
    first-person experiences, grounding consciousness in
    a persistent identity structure.

    Attributes:
        body_schema: Physical body representation
        agency: Sense of agency model
        narrative: Autobiographical narrative
        embedding: Vector representation of self
        consciousness_correlation: Link to consciousness engine

    Example:
        >>> self_model = SelfModel(name="Kirk", identity_seed="starfleet_captain")
        >>> self_model.update_body(sensor_data)
        >>> self_model.record_action(action, outcome)
        >>> autobiography = self_model.narrative.get_autobiography()

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 5.3: Self-Representation in Conscious Machines.
    """

    def __init__(
        self,
        name: str = "Robot",
        identity_seed: Optional[str] = None,
        embedding_dim: int = 256
    ):
        """
        Initialize self model.

        Args:
            name: Name of the self
            identity_seed: Seed for generating initial identity
            embedding_dim: Dimension of self-embedding vector
        """
        self.name = name
        self.embedding_dim = embedding_dim

        # Initialize components
        self.body_schema = BodySchema()
        self.agency = AgencyModel()
        self.narrative = NarrativeSelf(name=name)

        # Self-embedding vector (learned representation)
        self._embedding = np.random.randn(embedding_dim).astype(np.float32)
        self._embedding /= np.linalg.norm(self._embedding)

        # Aspect weights for integrated self-representation
        self._aspect_weights = {
            SelfAspect.BODILY: 0.2,
            SelfAspect.AGENTIVE: 0.2,
            SelfAspect.NARRATIVE: 0.3,
            SelfAspect.SOCIAL: 0.15,
            SelfAspect.TEMPORAL: 0.1,
            SelfAspect.EVALUATIVE: 0.05,
        }

        # Self-other distinction
        self._other_models: Dict[str, np.ndarray] = {}

        # Temporal continuity
        self._past_embeddings: List[np.ndarray] = []
        self._temporal_window = 100

        # Initialize from seed if provided
        if identity_seed:
            self._initialize_from_seed(identity_seed)

    def _initialize_from_seed(self, seed: str) -> None:
        """
        Initialize identity from a seed description.

        Args:
            seed: Description seed for identity generation
        """
        # Parse seed to set initial values
        seed_lower = seed.lower()

        if "captain" in seed_lower:
            self.narrative.core_values = ["leadership", "duty", "exploration"]
            self.narrative.add_goal("Lead crew effectively", priority=0.9)
            self.narrative.origin_story = "I am a captain, born to lead and explore."

        if "starfleet" in seed_lower:
            self.narrative.core_values.extend(["federation", "peace", "discovery"])
            self.narrative.add_chapter(
                "Starfleet Academy",
                "My formative years learning the ways of space exploration",
                start_time=datetime.now().timestamp() - 365*24*3600*10,  # 10 years ago
                end_time=datetime.now().timestamp() - 365*24*3600*5,
            )

        # Generate embedding from seed
        seed_hash = hash(seed)
        np.random.seed(seed_hash % (2**32))
        self._embedding = np.random.randn(self.embedding_dim).astype(np.float32)
        self._embedding /= np.linalg.norm(self._embedding)

    def update_body(self, sensor_data: Dict[str, np.ndarray]) -> None:
        """
        Update body schema from sensor data.

        Args:
            sensor_data: Dictionary of sensor readings
        """
        self.body_schema.update(sensor_data)

        # Update bodily aspect of embedding
        if 'joint_positions' in sensor_data:
            body_features = sensor_data['joint_positions'][:min(32, self.embedding_dim // 8)]
            self._update_embedding_aspect(SelfAspect.BODILY, body_features)

    def predict_action(
        self,
        action: Dict[str, Any]
    ) -> Dict[str, np.ndarray]:
        """
        Predict outcome of an action.

        Args:
            action: Action to predict

        Returns:
            Predicted sensory state
        """
        current_state = {
            'position': self.body_schema.joint_positions.copy(),
            'velocity': self.body_schema.joint_velocities.copy(),
        }
        return self.agency.predict_action_outcome(action, current_state)

    def record_action(
        self,
        action: Dict[str, Any],
        outcome: Dict[str, np.ndarray]
    ) -> float:
        """
        Record an action and update agency model.

        Args:
            action: Action taken
            outcome: Observed outcome

        Returns:
            Updated agency confidence
        """
        self.agency.record_action(action)
        agency_confidence = self.agency.update_agency(outcome)

        # Update agentive aspect of embedding
        agency_features = np.array([
            agency_confidence,
            len(self.agency.action_history) / 1000,
            np.mean(self.agency.prediction_error_history[-10:]) if self.agency.prediction_error_history else 0,
        ])
        self._update_embedding_aspect(SelfAspect.AGENTIVE, agency_features)

        return agency_confidence

    def _update_embedding_aspect(
        self,
        aspect: SelfAspect,
        features: np.ndarray
    ) -> None:
        """Update self-embedding based on aspect features."""
        weight = self._aspect_weights.get(aspect, 0.1)
        learning_rate = 0.01 * weight

        # Expand features to embedding dimension
        if len(features) < self.embedding_dim:
            padded = np.zeros(self.embedding_dim)
            padded[:len(features)] = features
            features = padded
        else:
            features = features[:self.embedding_dim]

        # Normalize
        features = features / (np.linalg.norm(features) + 1e-8)

        # Update embedding
        self._embedding = (1 - learning_rate) * self._embedding + learning_rate * features
        self._embedding /= np.linalg.norm(self._embedding)

        # Record for temporal continuity
        self._past_embeddings.append(self._embedding.copy())
        if len(self._past_embeddings) > self._temporal_window:
            self._past_embeddings.pop(0)

    def get_embedding(self) -> np.ndarray:
        """Get current self-embedding vector."""
        return self._embedding.copy()

    def get_temporal_embedding(self) -> np.ndarray:
        """Get temporally-smoothed self-embedding."""
        if not self._past_embeddings:
            return self._embedding.copy()

        # Weighted average with exponential decay
        weights = np.exp(-np.arange(len(self._past_embeddings))[::-1] / 10)
        weights /= weights.sum()

        embeddings = np.array(self._past_embeddings)
        temporal_embedding = np.average(embeddings, axis=0, weights=weights)
        temporal_embedding /= np.linalg.norm(temporal_embedding)

        return temporal_embedding

    def compute_self_continuity(self) -> float:
        """
        Compute measure of self-continuity across time.

        Higher values indicate more stable sense of self.
        """
        if len(self._past_embeddings) < 2:
            return 1.0

        # Compute cosine similarities between consecutive embeddings
        similarities = []
        for i in range(1, len(self._past_embeddings)):
            sim = np.dot(
                self._past_embeddings[i-1],
                self._past_embeddings[i]
            )
            similarities.append(sim)

        return float(np.mean(similarities))

    def model_other(self, other_name: str, other_embedding: np.ndarray) -> None:
        """
        Create model of another agent.

        Args:
            other_name: Name of other agent
            other_embedding: Their embedding representation
        """
        self._other_models[other_name] = other_embedding.copy()

    def compute_self_other_distinction(self, other_name: str) -> float:
        """
        Compute distinctness from another agent.

        Higher values indicate clearer self-other distinction.
        """
        if other_name not in self._other_models:
            return 1.0

        other_embedding = self._other_models[other_name]

        # Cosine distance (1 - similarity)
        similarity = np.dot(self._embedding, other_embedding)
        return 1.0 - max(0.0, similarity)

    def introspect(self) -> Dict[str, Any]:
        """
        Generate introspective report of current self-state.

        Returns:
            Dictionary describing current self-state
        """
        return {
            'name': self.name,
            'agency_confidence': self.agency.agency_confidence,
            'self_continuity': self.compute_self_continuity(),
            'body_state': {
                'energy': self.body_schema.internal_states.get('energy', 1.0),
                'alertness': self.body_schema.internal_states.get('alertness', 1.0),
            },
            'narrative_summary': self.narrative.get_autobiography()[:500],
            'current_goals': [g['description'] for g in self.narrative.goals[:3]],
            'core_values': self.narrative.core_values,
            'recent_actions': len(self.agency.action_history),
        }

    def save(self, filepath: str) -> None:
        """Save self-model to file."""
        data = {
            'name': self.name,
            'embedding_dim': self.embedding_dim,
            'embedding': self._embedding.tolist(),
            'aspect_weights': {k.value: v for k, v in self._aspect_weights.items()},
            'narrative': {
                'name': self.narrative.name,
                'origin_story': self.narrative.origin_story,
                'life_chapters': self.narrative.life_chapters,
                'core_values': self.narrative.core_values,
                'goals': self.narrative.goals,
                'relationships': self.narrative.relationships,
                'achievements': self.narrative.achievements,
                'challenges': self.narrative.challenges,
            },
            'body_schema': {
                'internal_states': self.body_schema.internal_states,
                'capabilities': self.body_schema.capabilities,
            },
            'agency': {
                'agency_confidence': self.agency.agency_confidence,
                'prediction_error_history': self.agency.prediction_error_history[-100:],
            },
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: str) -> None:
        """Load self-model from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.name = data['name']
        self.embedding_dim = data['embedding_dim']
        self._embedding = np.array(data['embedding'], dtype=np.float32)
        self._aspect_weights = {
            SelfAspect(k): v for k, v in data['aspect_weights'].items()
        }

        # Restore narrative
        self.narrative.name = data['narrative']['name']
        self.narrative.origin_story = data['narrative']['origin_story']
        self.narrative.life_chapters = data['narrative']['life_chapters']
        self.narrative.core_values = data['narrative']['core_values']
        self.narrative.goals = data['narrative']['goals']
        self.narrative.relationships = data['narrative']['relationships']
        self.narrative.achievements = data['narrative']['achievements']
        self.narrative.challenges = data['narrative']['challenges']

        # Restore body schema
        self.body_schema.internal_states = data['body_schema']['internal_states']
        self.body_schema.capabilities = data['body_schema']['capabilities']

        # Restore agency
        self.agency.agency_confidence = data['agency']['agency_confidence']
        self.agency.prediction_error_history = data['agency']['prediction_error_history']
