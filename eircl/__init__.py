"""
EIRCL - Embodied Intelligent Robotics Code Library
===================================================

International top-tier library for embodied conscious robotics, enabling
the creation of "Identity-Vita-Assigned" (IVA) conscious humanoids.

Core Modules:
    - consciousness_engine: IIT 4.0 implementation for Φ calculation
    - cognitive_identity: IVA & ANR associative neural architecture
    - quantum_bio: Orch OR quantum biological simulation
    - soft_robotics: IPMC and SMA physics engines
    - energy_management: Betavoltaic deep-time energy scheduling
    - security: Quantum-resistant identity protection

Theoretical Foundations:
    - Integrated Information Theory (IIT 4.0) by Tononi et al.
    - Orchestrated Objective Reduction (Orch OR) by Penrose-Hameroff
    - Biomimetic Humanoid Robots with Human Consciousness (Shahinpoor)

Example:
    >>> from eircl import ConsciousnessEngine, IdentityVita, HumanoidController
    >>> engine = ConsciousnessEngine(num_elements=128, gpu_enabled=True)
    >>> identity = IdentityVita(name="Kirk", biographical_seed="starfleet_captain")
    >>> controller = HumanoidController(consciousness=engine, identity=identity)
    >>> controller.run()

Author: EIRCL Development Team
Version: 1.0.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "EIRCL Development Team"
__license__ = "MIT"

# Core imports
from eircl.consciousness_engine import (
    ConsciousnessEngine,
    IntegratedInformationCalculator,
    TransitionProbabilityMatrix,
    MinimumInformationPartition,
    PhiCalculator,
)

from eircl.cognitive_identity import (
    IdentityVita,
    AssociativeNeuralArchitecture,
    HebbianLearner,
    BiographicalMemory,
    SelfModel,
)

from eircl.quantum_bio import (
    MicrotubuleSimulator,
    OrchORProcessor,
    QuantumKeyDistribution,
    ObjectiveReductionEngine,
)

from eircl.soft_robotics import (
    IPMCActuator,
    SMAController,
    PoissonNernstPlanckSolver,
    PreisachHysteresisModel,
    BiomimeticMotionPlanner,
)

from eircl.energy_management import (
    BetavoltaicScheduler,
    DeepTimeEnergyManager,
    PowerStateController,
)

from eircl.security import (
    IdentityProtectionSystem,
    QuantumResistantCrypto,
    SideChannelDefense,
)

# High-level controller
from eircl.controller import HumanoidController

__all__ = [
    # Consciousness Engine
    "ConsciousnessEngine",
    "IntegratedInformationCalculator",
    "TransitionProbabilityMatrix",
    "MinimumInformationPartition",
    "PhiCalculator",
    # Cognitive Identity
    "IdentityVita",
    "AssociativeNeuralArchitecture",
    "HebbianLearner",
    "BiographicalMemory",
    "SelfModel",
    # Quantum Biology
    "MicrotubuleSimulator",
    "OrchORProcessor",
    "QuantumKeyDistribution",
    "ObjectiveReductionEngine",
    # Soft Robotics
    "IPMCActuator",
    "SMAController",
    "PoissonNernstPlanckSolver",
    "PreisachHysteresisModel",
    "BiomimeticMotionPlanner",
    # Energy Management
    "BetavoltaicScheduler",
    "DeepTimeEnergyManager",
    "PowerStateController",
    # Security
    "IdentityProtectionSystem",
    "QuantumResistantCrypto",
    "SideChannelDefense",
    # Controller
    "HumanoidController",
]
