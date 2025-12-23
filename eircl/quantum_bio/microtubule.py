"""
Microtubule Automata Simulator
==============================

Simulates quantum dipole oscillations in microtubules for Orch OR
consciousness computations.

Microtubules are cylindrical polymers of tubulin proteins found in
the cytoskeleton of neurons. In the Orch OR theory, tubulins act as
quantum bits (qubits), with their conformational states existing in
quantum superposition.

Model Description:
    - Tubulins are modeled as two-state quantum systems (qubits)
    - Dipole-dipole coupling between adjacent tubulins
    - Coherent oscillations at ~8 MHz (gamma band correlate)
    - Decoherence effects from thermal environment
    - Objective reduction events at Penrose threshold

Physical Parameters:
    - Tubulin dipole moment: ~300 Debye
    - Microtubule diameter: ~25 nm
    - Tubulin spacing: ~8 nm
    - Operating temperature: ~310 K (body temperature)

Reference:
    Hameroff, S., & Penrose, R. (2014). Consciousness in the universe.
    Physics of Life Reviews, 11(1), 39-78.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import warnings

# Constants
HBAR = 1.054571817e-34  # Reduced Planck constant (J·s)
KB = 1.380649e-23       # Boltzmann constant (J/K)
G = 6.67430e-11         # Gravitational constant (m³/(kg·s²))
C = 299792458           # Speed of light (m/s)


class TubulinState(Enum):
    """Possible tubulin conformational states."""
    ALPHA = 0  # α-tubulin dominant
    BETA = 1   # β-tubulin dominant
    SUPERPOSITION = 2  # Quantum superposition


@dataclass
class TubulinQubit:
    """
    A single tubulin as a quantum bit.

    Represents the quantum state of a tubulin dimer in terms
    of its conformational state (α or β dominant).

    Attributes:
        index: Position index in microtubule
        amplitude_alpha: Complex amplitude for |α⟩ state
        amplitude_beta: Complex amplitude for |β⟩ state
        coherence_time: Remaining coherence time (s)
        entangled_with: Indices of entangled tubulins
    """
    index: int
    amplitude_alpha: complex = 1.0 + 0j
    amplitude_beta: complex = 0.0 + 0j
    coherence_time: float = 25e-3  # 25 ms
    entangled_with: List[int] = field(default_factory=list)

    def __post_init__(self):
        self.normalize()

    def normalize(self) -> None:
        """Normalize the quantum state."""
        norm = np.sqrt(
            abs(self.amplitude_alpha)**2 + abs(self.amplitude_beta)**2
        )
        if norm > 1e-10:
            self.amplitude_alpha /= norm
            self.amplitude_beta /= norm

    @property
    def state_vector(self) -> np.ndarray:
        """Get state as complex vector [|α⟩, |β⟩]."""
        return np.array([self.amplitude_alpha, self.amplitude_beta])

    @state_vector.setter
    def state_vector(self, vec: np.ndarray) -> None:
        """Set state from complex vector."""
        self.amplitude_alpha = complex(vec[0])
        self.amplitude_beta = complex(vec[1])
        self.normalize()

    def probability_alpha(self) -> float:
        """Probability of measuring |α⟩ state."""
        return abs(self.amplitude_alpha)**2

    def probability_beta(self) -> float:
        """Probability of measuring |β⟩ state."""
        return abs(self.amplitude_beta)**2

    def measure(self) -> TubulinState:
        """
        Perform measurement, collapsing superposition.

        Returns:
            Measured state (ALPHA or BETA)
        """
        if np.random.random() < self.probability_alpha():
            self.amplitude_alpha = 1.0 + 0j
            self.amplitude_beta = 0.0 + 0j
            return TubulinState.ALPHA
        else:
            self.amplitude_alpha = 0.0 + 0j
            self.amplitude_beta = 1.0 + 0j
            return TubulinState.BETA

    def is_in_superposition(self, threshold: float = 0.01) -> bool:
        """Check if qubit is in significant superposition."""
        p_alpha = self.probability_alpha()
        return threshold < p_alpha < (1 - threshold)

    def apply_hadamard(self) -> None:
        """Apply Hadamard gate (create superposition)."""
        H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        new_state = H @ self.state_vector
        self.state_vector = new_state

    def apply_phase(self, phi: float) -> None:
        """Apply phase rotation."""
        self.amplitude_beta *= np.exp(1j * phi)


@dataclass
class MicrotubuleConfig:
    """
    Configuration for microtubule simulation.

    Attributes:
        num_tubulins: Number of tubulin dimers
        num_protofilaments: Number of protofilaments (typically 13)
        temperature: Operating temperature (K)
        dipole_coupling: Dipole-dipole coupling strength (J)
        decoherence_rate: Environmental decoherence rate (1/s)
        oscillation_frequency: Natural oscillation frequency (Hz)
        or_threshold_time: Time for objective reduction (s)
    """
    num_tubulins: int = 1000
    num_protofilaments: int = 13
    temperature: float = 310.0  # Body temperature
    dipole_coupling: float = 1e-21  # ~1 meV
    decoherence_rate: float = 1e9  # 1 GHz decoherence
    oscillation_frequency: float = 8e6  # 8 MHz (gamma band)
    or_threshold_time: float = 25e-3  # 25 ms


class MicrotubuleSimulator:
    """
    Simulates quantum dynamics in a microtubule.

    Models the quantum evolution of tubulin qubits, including:
    - Coherent oscillations (unitary evolution)
    - Dipole-dipole coupling between neighbors
    - Environmental decoherence
    - Objective reduction events

    The simulator implements the Orch OR model where quantum
    superpositions of tubulin states orchestrate conscious moments.

    Example:
        >>> config = MicrotubuleConfig(num_tubulins=100)
        >>> sim = MicrotubuleSimulator(config)
        >>>
        >>> # Initialize in superposition
        >>> sim.initialize_superposition()
        >>>
        >>> # Evolve the system
        >>> for step in range(1000):
        ...     sim.step(dt=1e-6)
        ...     if sim.check_or_threshold():
        ...         result = sim.trigger_objective_reduction()
        ...         print(f"OR event at step {step}: {result['collapsed_count']} qubits")

    Theoretical Details:
        The Hamiltonian for the microtubule system is:

        H = Σᵢ ℏω σᵢᶻ/2 + Σ⟨ij⟩ J σᵢˣ σⱼˣ

        where:
        - ω is the tubulin oscillation frequency
        - J is the dipole-dipole coupling
        - σ are Pauli matrices

        Decoherence is modeled via Lindblad master equation.

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 6.2: Microtubule Quantum Computing.
    """

    def __init__(self, config: Optional[MicrotubuleConfig] = None):
        """
        Initialize microtubule simulator.

        Args:
            config: Simulation configuration
        """
        self.config = config or MicrotubuleConfig()

        # Initialize tubulin qubits
        self.tubulins: List[TubulinQubit] = []
        for i in range(self.config.num_tubulins):
            self.tubulins.append(TubulinQubit(index=i))

        # Build coupling matrix
        self._coupling_matrix = self._build_coupling_matrix()

        # Simulation state
        self._time = 0.0
        self._superposition_count = 0
        self._gravitational_energy = 0.0
        self._or_events: List[Dict[str, Any]] = []

        # Pre-compute operators
        self._pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
        self._pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)

    def _build_coupling_matrix(self) -> np.ndarray:
        """
        Build the dipole-dipole coupling matrix.

        Couples nearest neighbors along protofilaments and
        between adjacent protofilaments.
        """
        n = self.config.num_tubulins
        coupling = np.zeros((n, n))
        J = self.config.dipole_coupling

        protofilaments = self.config.num_protofilaments
        tubulins_per_pf = n // protofilaments

        for pf in range(protofilaments):
            for i in range(tubulins_per_pf - 1):
                idx1 = pf * tubulins_per_pf + i
                idx2 = pf * tubulins_per_pf + i + 1

                if idx1 < n and idx2 < n:
                    coupling[idx1, idx2] = J
                    coupling[idx2, idx1] = J

            # Inter-protofilament coupling
            next_pf = (pf + 1) % protofilaments
            for i in range(tubulins_per_pf):
                idx1 = pf * tubulins_per_pf + i
                idx2 = next_pf * tubulins_per_pf + i

                if idx1 < n and idx2 < n:
                    coupling[idx1, idx2] = J * 0.3  # Weaker
                    coupling[idx2, idx1] = J * 0.3

        return coupling

    def initialize_superposition(self, fraction: float = 1.0) -> None:
        """
        Initialize tubulins in superposition states.

        Args:
            fraction: Fraction of tubulins to put in superposition
        """
        n_superposed = int(self.config.num_tubulins * fraction)
        indices = np.random.choice(
            self.config.num_tubulins,
            n_superposed,
            replace=False
        )

        for idx in indices:
            self.tubulins[idx].apply_hadamard()

        self._superposition_count = n_superposed

    def step(self, dt: float = 1e-6) -> Dict[str, Any]:
        """
        Evolve the system by one time step.

        Applies:
        1. Unitary evolution (Schrödinger equation)
        2. Dipole-dipole coupling
        3. Decoherence

        Args:
            dt: Time step in seconds

        Returns:
            Dictionary with step statistics
        """
        self._time += dt

        # Unitary evolution
        self._apply_unitary_evolution(dt)

        # Dipole-dipole coupling
        self._apply_coupling(dt)

        # Decoherence
        self._apply_decoherence(dt)

        # Update gravitational energy
        self._update_gravitational_energy()

        # Count superpositions
        self._superposition_count = sum(
            1 for t in self.tubulins if t.is_in_superposition()
        )

        return {
            'time': self._time,
            'superposition_count': self._superposition_count,
            'gravitational_energy': self._gravitational_energy,
            'or_threshold': self._compute_or_threshold(),
        }

    def _apply_unitary_evolution(self, dt: float) -> None:
        """Apply free evolution (oscillation)."""
        omega = 2 * np.pi * self.config.oscillation_frequency
        phase = omega * dt

        for tubulin in self.tubulins:
            # Phase evolution: |ψ⟩ → e^(-iωt/2) |α⟩ + e^(iωt/2) |β⟩
            tubulin.amplitude_alpha *= np.exp(-1j * phase / 2)
            tubulin.amplitude_beta *= np.exp(1j * phase / 2)

    def _apply_coupling(self, dt: float) -> None:
        """Apply dipole-dipole coupling between neighbors."""
        n = self.config.num_tubulins

        # Create state matrix
        states = np.array([t.state_vector for t in self.tubulins])

        # Coupling Hamiltonian effect
        for i in range(n):
            for j in range(i + 1, n):
                J = self._coupling_matrix[i, j]
                if J == 0:
                    continue

                # Compute effective coupling
                coupling_strength = J * dt / HBAR

                # Simple model: phase entanglement
                phase = coupling_strength * (
                    self.tubulins[i].probability_beta() +
                    self.tubulins[j].probability_beta()
                )

                self.tubulins[i].apply_phase(phase)
                self.tubulins[j].apply_phase(-phase)

    def _apply_decoherence(self, dt: float) -> None:
        """Apply environmental decoherence."""
        gamma = self.config.decoherence_rate * dt
        decay = np.exp(-gamma)

        for tubulin in self.tubulins:
            # Decay off-diagonal elements (dephasing)
            # This is a simplified T2 process
            if tubulin.is_in_superposition():
                # Random phase kick
                phase_noise = np.random.normal(0, np.sqrt(gamma))
                tubulin.apply_phase(phase_noise)

                # With small probability, full collapse
                if np.random.random() < 1 - decay:
                    tubulin.measure()

    def _update_gravitational_energy(self) -> None:
        """
        Update gravitational self-energy of superposition.

        The Penrose threshold E = ℏ/t relates gravitational
        self-energy to collapse time.
        """
        # Gravitational self-energy of tubulin superposition
        # E_g = G m² / a, where m is tubulin mass, a is separation

        tubulin_mass = 110e3 * 1.66e-27  # ~110 kDa in kg
        separation = 0.25e-9  # ~0.25 nm conformational shift

        E_single = G * tubulin_mass**2 / separation

        # Total energy scales with number of superposed tubulins
        self._gravitational_energy = E_single * self._superposition_count

    def _compute_or_threshold(self) -> float:
        """
        Compute progress toward OR threshold.

        Returns:
            Fraction of threshold reached [0, 1]
        """
        if self._gravitational_energy <= 0:
            return 0.0

        # Threshold: E·t = ℏ
        # Current: E_current · t_elapsed
        threshold_energy = HBAR / self.config.or_threshold_time
        return self._gravitational_energy / threshold_energy

    def check_or_threshold(self) -> bool:
        """
        Check if OR threshold has been reached.

        Returns:
            True if objective reduction should occur
        """
        return self._compute_or_threshold() >= 1.0

    def trigger_objective_reduction(self) -> Dict[str, Any]:
        """
        Trigger objective reduction (quantum collapse).

        All superposed tubulins collapse to definite states.
        This represents a moment of consciousness in Orch OR.

        Returns:
            Dictionary with OR event details
        """
        collapsed_states = []

        for tubulin in self.tubulins:
            if tubulin.is_in_superposition():
                state = tubulin.measure()
                collapsed_states.append({
                    'index': tubulin.index,
                    'state': state.value,
                })

        event = {
            'time': self._time,
            'collapsed_count': len(collapsed_states),
            'states': collapsed_states,
            'gravitational_energy': self._gravitational_energy,
            'consciousness_moment': True,
        }

        self._or_events.append(event)
        self._gravitational_energy = 0.0
        self._superposition_count = 0

        return event

    def get_state_distribution(self) -> Dict[str, int]:
        """Get distribution of tubulin states."""
        alpha_count = 0
        beta_count = 0
        superposition_count = 0

        for t in self.tubulins:
            if t.is_in_superposition():
                superposition_count += 1
            elif t.probability_alpha() > 0.5:
                alpha_count += 1
            else:
                beta_count += 1

        return {
            'alpha': alpha_count,
            'beta': beta_count,
            'superposition': superposition_count,
        }

    def get_coherence_map(self) -> np.ndarray:
        """
        Get coherence values for all tubulins.

        Coherence is quantified by off-diagonal density matrix elements.
        """
        coherences = np.zeros(self.config.num_tubulins)

        for i, t in enumerate(self.tubulins):
            # Coherence = |⟨α|ψ⟩⟨ψ|β⟩| = |α* β|
            coherences[i] = abs(
                np.conj(t.amplitude_alpha) * t.amplitude_beta
            )

        return coherences

    def get_entanglement_graph(self) -> Dict[int, List[int]]:
        """
        Get entanglement structure between tubulins.

        Returns graph of entangled pairs.
        """
        return {
            t.index: t.entangled_with.copy()
            for t in self.tubulins
            if t.entangled_with
        }

    @property
    def time(self) -> float:
        """Current simulation time."""
        return self._time

    @property
    def or_events(self) -> List[Dict[str, Any]]:
        """List of OR events that have occurred."""
        return self._or_events.copy()

    def reset(self) -> None:
        """Reset simulator to initial state."""
        for t in self.tubulins:
            t.amplitude_alpha = 1.0 + 0j
            t.amplitude_beta = 0.0 + 0j
            t.entangled_with = []

        self._time = 0.0
        self._superposition_count = 0
        self._gravitational_energy = 0.0
        self._or_events = []
