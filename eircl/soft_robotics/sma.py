"""
Shape Memory Alloy (SMA) Controller with Preisach Hysteresis
=============================================================

Implements physics-based simulation and control of SMA actuators
with accurate hysteresis modeling using the Preisach model.

SMA Physics:
    Shape Memory Alloys (e.g., Nitinol) exhibit two phases:
    - Martensite (M): Low temperature, deformable
    - Austenite (A): High temperature, rigid, remembered shape

    When heated above transformation temperature, SMA contracts
    to its austenite form, generating force.

Hysteresis Modeling:
    SMA exhibits complex hysteresis due to phase transformation.
    The Preisach model captures this behavior using:
    - Relay operators γ[α,β] with switching thresholds
    - Weighting function μ(α,β) for contribution
    - Memory of past extrema

Performance:
    - Strain: 4-8%
    - Stress: 200-800 MPa
    - Response time: 0.1-10 s
    - Cycles: >1 million

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Chapter 9: Shape Memory Alloy Muscles.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class SMAPhase(Enum):
    """SMA crystallographic phase."""
    MARTENSITE = "martensite"
    AUSTENITE = "austenite"
    MIXED = "mixed"


@dataclass
class SMAProperties:
    """
    Physical properties of an SMA actuator.

    Attributes:
        length: Wire length (m)
        diameter: Wire diameter (m)
        max_strain: Maximum recoverable strain
        austenite_start: Austenite start temperature (K)
        austenite_finish: Austenite finish temperature (K)
        martensite_start: Martensite start temperature (K)
        martensite_finish: Martensite finish temperature (K)
        austenite_modulus: Young's modulus in austenite (Pa)
        martensite_modulus: Young's modulus in martensite (Pa)
        resistivity: Electrical resistivity (Ω·m)
        density: Mass density (kg/m³)
        specific_heat: Specific heat capacity (J/(kg·K))
        latent_heat: Phase transformation latent heat (J/kg)
        convection_coeff: Convection heat transfer coefficient (W/(m²·K))
    """
    length: float = 0.1  # 100 mm
    diameter: float = 0.5e-3  # 0.5 mm
    max_strain: float = 0.04  # 4%
    austenite_start: float = 343.0  # 70°C
    austenite_finish: float = 363.0  # 90°C
    martensite_start: float = 333.0  # 60°C
    martensite_finish: float = 313.0  # 40°C
    austenite_modulus: float = 83e9  # 83 GPa
    martensite_modulus: float = 28e9  # 28 GPa
    resistivity: float = 100e-8  # 100 µΩ·cm
    density: float = 6450.0  # kg/m³
    specific_heat: float = 837.0  # J/(kg·K)
    latent_heat: float = 24200.0  # J/kg
    convection_coeff: float = 50.0  # W/(m²·K)

    @property
    def cross_section_area(self) -> float:
        """Wire cross-sectional area (m²)."""
        return np.pi * (self.diameter / 2)**2

    @property
    def surface_area(self) -> float:
        """Wire surface area for heat transfer (m²)."""
        return np.pi * self.diameter * self.length

    @property
    def volume(self) -> float:
        """Wire volume (m³)."""
        return self.cross_section_area * self.length

    @property
    def mass(self) -> float:
        """Wire mass (kg)."""
        return self.volume * self.density

    @property
    def resistance(self) -> float:
        """Electrical resistance (Ω)."""
        return self.resistivity * self.length / self.cross_section_area


@dataclass
class RelayOperator:
    """
    Preisach relay operator γ[α,β].

    A relay operator has two switching thresholds:
    - α (up-switching): output goes high when input exceeds α
    - β (down-switching): output goes low when input goes below β

    The operator has memory: it retains its last output state
    when input is between β and α.

    Attributes:
        alpha: Up-switching threshold
        beta: Down-switching threshold
        state: Current output state (0 or 1)
    """
    alpha: float
    beta: float
    state: int = 0

    def __post_init__(self):
        if self.beta >= self.alpha:
            raise ValueError("beta must be less than alpha")

    def update(self, input_value: float) -> int:
        """
        Update relay state based on input.

        Args:
            input_value: Current input value

        Returns:
            Relay output (0 or 1)
        """
        if input_value >= self.alpha:
            self.state = 1
        elif input_value <= self.beta:
            self.state = 0
        # Otherwise, retain previous state (hysteresis)
        return self.state


@dataclass
class PreisachConfig:
    """
    Configuration for Preisach hysteresis model.

    Attributes:
        n_relays: Number of relay operators
        alpha_range: Range of up-switching thresholds
        beta_range: Range of down-switching thresholds
        weight_type: Distribution of relay weights
    """
    n_relays: int = 100
    alpha_range: Tuple[float, float] = (313.0, 363.0)  # Temperature range
    beta_range: Tuple[float, float] = (313.0, 363.0)
    weight_type: str = "gaussian"


class PreisachHysteresisModel:
    """
    Preisach model for SMA hysteresis.

    The Preisach model represents hysteresis as a weighted sum
    of relay operators:

    f(t) = ∫∫ μ(α,β) γ[α,β](u(t)) dα dβ

    where:
    - γ[α,β] are relay operators with thresholds (α,β)
    - μ(α,β) is the Preisach weighting function
    - u(t) is the input (temperature)
    - f(t) is the output (martensite fraction)

    Example:
        >>> config = PreisachConfig(n_relays=50)
        >>> model = PreisachHysteresisModel(config)
        >>>
        >>> # Simulate heating
        >>> for T in np.linspace(300, 370, 100):
        ...     xi = model.update(T)
        ...     print(f"T={T:.0f}K, ξ_martensite={xi:.3f}")

    Reference:
        Mayergoyz, I. D. (2003). Mathematical Models of Hysteresis.
        Springer-Verlag.
    """

    def __init__(self, config: Optional[PreisachConfig] = None):
        """
        Initialize Preisach model.

        Args:
            config: Model configuration
        """
        self.config = config or PreisachConfig()

        # Create relay operators
        self.relays: List[RelayOperator] = []
        self.weights: List[float] = []
        self._create_relays()

        # Memory for wiping-out property
        self._extrema_history: List[float] = []
        self._max_history_length = 100

    def _create_relays(self) -> None:
        """Create relay operators with weights."""
        n = self.config.n_relays
        alpha_min, alpha_max = self.config.alpha_range
        beta_min, beta_max = self.config.beta_range

        for i in range(n):
            # Distribute relays in the Preisach plane
            # Alpha values (up-switching)
            alpha = alpha_min + (alpha_max - alpha_min) * i / (n - 1)

            # Beta values (down-switching, must be < alpha)
            # Distribute below alpha
            beta_fraction = np.random.random()
            beta = beta_min + (min(alpha, beta_max) - beta_min) * beta_fraction

            if beta >= alpha:
                beta = alpha - 1.0

            self.relays.append(RelayOperator(alpha=alpha, beta=beta))

            # Compute weight based on Gaussian distribution
            if self.config.weight_type == "gaussian":
                center_alpha = (alpha_max + alpha_min) / 2
                center_beta = (beta_max + beta_min) / 2
                sigma = (alpha_max - alpha_min) / 4

                weight = np.exp(
                    -((alpha - center_alpha)**2 + (beta - center_beta)**2) /
                    (2 * sigma**2)
                )
            else:
                weight = 1.0 / n

            self.weights.append(weight)

        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]

    def update(self, temperature: float) -> float:
        """
        Update model with new temperature and return martensite fraction.

        Args:
            temperature: Current temperature (K)

        Returns:
            Martensite fraction ξ ∈ [0, 1]
        """
        # Update extrema history
        self._update_extrema(temperature)

        # Update all relays
        total_output = 0.0
        for relay, weight in zip(self.relays, self.weights):
            output = relay.update(temperature)
            total_output += weight * output

        # Output is austenite fraction, return martensite fraction
        martensite_fraction = 1.0 - total_output
        return np.clip(martensite_fraction, 0.0, 1.0)

    def _update_extrema(self, value: float) -> None:
        """Update extrema history for wiping-out property."""
        if not self._extrema_history:
            self._extrema_history.append(value)
            return

        last = self._extrema_history[-1]

        # Detect extrema (direction change)
        if len(self._extrema_history) >= 2:
            prev = self._extrema_history[-2]
            if (value - last) * (last - prev) < 0:
                # Direction changed, record extremum
                if len(self._extrema_history) >= self._max_history_length:
                    self._extrema_history.pop(0)

        self._extrema_history.append(value)

    def reset(self) -> None:
        """Reset model to initial state."""
        for relay in self.relays:
            relay.state = 0
        self._extrema_history = []


@dataclass
class SMAConfig:
    """
    Configuration for SMA actuator.

    Attributes:
        properties: Physical properties
        preisach_config: Hysteresis model configuration
        ambient_temperature: Ambient temperature (K)
        control_mode: Control mode ('current', 'position')
        max_current: Maximum current limit (A)
    """
    properties: Optional[SMAProperties] = None
    preisach_config: Optional[PreisachConfig] = None
    ambient_temperature: float = 298.0  # 25°C
    control_mode: str = "current"
    max_current: float = 2.0


class SMAController:
    """
    Complete SMA actuator model with thermal dynamics and control.

    Combines:
    - Electrical heating model
    - Heat transfer (convection)
    - Phase transformation (Preisach hysteresis)
    - Mechanical strain output
    - Control algorithms

    Example:
        >>> config = SMAConfig()
        >>> sma = SMAController(config)
        >>>
        >>> # Heat the wire
        >>> sma.set_current(1.5)  # 1.5 A
        >>>
        >>> for _ in range(1000):
        ...     result = sma.update(dt=0.01)
        ...     print(f"Temp: {result['temperature']:.1f}K, "
        ...           f"Strain: {result['strain']*100:.2f}%")

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 9.3: SMA Actuation and Control.
    """

    def __init__(self, config: Optional[SMAConfig] = None):
        """
        Initialize SMA controller.

        Args:
            config: Controller configuration
        """
        self.config = config or SMAConfig()
        self.props = self.config.properties or SMAProperties()
        self.hysteresis = PreisachHysteresisModel(
            self.config.preisach_config or PreisachConfig()
        )

        # State variables
        self.temperature = self.config.ambient_temperature
        self.current = 0.0
        self.martensite_fraction = 1.0  # Start in martensite
        self.strain = 0.0

        # Control state
        self.target_current = 0.0
        self.target_position = 0.0

        # Time
        self.time = 0.0

    def set_current(self, current: float) -> None:
        """
        Set heating current.

        Args:
            current: Current (A)
        """
        current = np.clip(current, 0.0, self.config.max_current)
        self.target_current = current

    def set_target_strain(self, strain: float) -> None:
        """
        Set target strain for position control.

        Args:
            strain: Target strain (0 to max_strain)
        """
        strain = np.clip(strain, 0.0, self.props.max_strain)
        self.target_position = strain

    def update(self, dt: float = 0.01) -> Dict[str, float]:
        """
        Update SMA state by one time step.

        Computes:
        1. Joule heating from current
        2. Convective cooling
        3. Phase transformation (temperature → martensite fraction)
        4. Mechanical strain from martensite fraction

        Args:
            dt: Time step (s)

        Returns:
            Dictionary with state variables
        """
        self.time += dt

        # Control
        if self.config.control_mode == 'position':
            self._position_control()
        self.current = self.target_current

        # Thermal dynamics
        self._update_temperature(dt)

        # Phase transformation
        self.martensite_fraction = self.hysteresis.update(self.temperature)

        # Mechanical strain
        self._update_strain()

        return {
            'time': self.time,
            'temperature': self.temperature,
            'current': self.current,
            'martensite_fraction': self.martensite_fraction,
            'strain': self.strain,
            'displacement': self.strain * self.props.length,
            'phase': self._get_phase().value,
        }

    def _update_temperature(self, dt: float) -> None:
        """
        Update temperature based on heating and cooling.

        dT/dt = (Q_joule - Q_convection + Q_latent) / (m * c_p)
        """
        # Joule heating
        R = self.props.resistance
        Q_joule = self.current**2 * R

        # Convective cooling
        h = self.props.convection_coeff
        A = self.props.surface_area
        T_amb = self.config.ambient_temperature
        Q_convection = h * A * (self.temperature - T_amb)

        # Latent heat (simplified)
        # During phase transformation, absorb/release latent heat
        Q_latent = 0.0

        # Heat balance
        m = self.props.mass
        c_p = self.props.specific_heat

        dT_dt = (Q_joule - Q_convection + Q_latent) / (m * c_p)
        self.temperature += dT_dt * dt

        # Limit temperature (prevent overheating)
        self.temperature = np.clip(self.temperature, 250.0, 500.0)

    def _update_strain(self) -> None:
        """
        Update mechanical strain from martensite fraction.

        Strain is proportional to martensite fraction:
        ε = ε_max * ξ
        """
        self.strain = self.props.max_strain * self.martensite_fraction

    def _position_control(self) -> None:
        """Position control using strain feedback."""
        error = self.target_position - self.strain

        # Simple P control
        Kp = 5.0
        self.target_current = Kp * error

        # Clamp
        self.target_current = np.clip(
            self.target_current, 0.0, self.config.max_current
        )

    def _get_phase(self) -> SMAPhase:
        """Determine current phase from martensite fraction."""
        xi = self.martensite_fraction

        if xi > 0.95:
            return SMAPhase.MARTENSITE
        elif xi < 0.05:
            return SMAPhase.AUSTENITE
        else:
            return SMAPhase.MIXED

    def get_force(self, external_strain: float = 0.0) -> float:
        """
        Compute force generated by SMA.

        F = σ * A = E * ε * A

        Args:
            external_strain: Strain from external load

        Returns:
            Force (N)
        """
        # Effective modulus (mixture rule)
        E_a = self.props.austenite_modulus
        E_m = self.props.martensite_modulus
        xi = self.martensite_fraction
        E_eff = xi * E_m + (1 - xi) * E_a

        # Recovery strain (strain that wants to recover)
        recovery_strain = self.strain - external_strain

        # Force
        A = self.props.cross_section_area
        force = E_eff * recovery_strain * A

        return max(0.0, force)

    def reset(self) -> None:
        """Reset to initial state."""
        self.temperature = self.config.ambient_temperature
        self.current = 0.0
        self.martensite_fraction = 1.0
        self.strain = 0.0
        self.target_current = 0.0
        self.target_position = 0.0
        self.time = 0.0
        self.hysteresis.reset()
