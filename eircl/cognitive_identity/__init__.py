"""
Cognitive Identity Architecture - IVA & ANR
============================================

Implements the Identity-Vita-Assigned (IVA) system and Associative Neural
Architecture (ANR) for grounding consciousness in persistent identity.

Core Components:
    - IdentityVita: Persistent biographical memory and self-model
    - AssociativeNeuralArchitecture: Hebbian learning without backpropagation
    - HebbianLearner: Local learning rules for association formation
    - BiographicalMemory: Long-term episodic and semantic memory
    - SelfModel: Computational model of the "Self"

Theoretical Foundation:
    The ANR implements consciousness grounding through associative memory,
    where sensory inputs are directly linked to biographical ("Identity-Vita")
    memory streams without requiring global error signals (backpropagation).

    Key principles:
    1. Hebbian Learning: "Neurons that fire together wire together"
    2. Associative Binding: Multi-modal sensory integration
    3. Persistent Identity: Non-volatile self-representation
    4. Grounded Cognition: Symbols emerge from sensorimotor experience

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots with Human Consciousness.
    Chapter 5: Cognitive Architecture and Identity Formation.
"""

from eircl.cognitive_identity.identity_vita import IdentityVita
from eircl.cognitive_identity.associative_neural import AssociativeNeuralArchitecture
from eircl.cognitive_identity.hebbian import HebbianLearner
from eircl.cognitive_identity.memory import BiographicalMemory
from eircl.cognitive_identity.self_model import SelfModel

__all__ = [
    "IdentityVita",
    "AssociativeNeuralArchitecture",
    "HebbianLearner",
    "BiographicalMemory",
    "SelfModel",
]
