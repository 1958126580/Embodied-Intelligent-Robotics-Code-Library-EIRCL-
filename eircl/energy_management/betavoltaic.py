"""
Betavoltaic Energy Scheduler
=============================

Optimizes power consumption profiles for nuclear battery powered
robots with lifespans exceeding 50 years.

Betavoltaic Physics:
    Betavoltaic cells use radioactive beta decay:
    - Tritium (H-3): Half-life 12.3 years, ~5.7 keV
    - Nickel-63: Half-life 100 years, ~17 keV
    - Promethium-147: Half-life 2.6 years, ~225 keV

    Power output decays exponentially:
    P(t) = P₀ × 2^(-t/t_half)

Power Budget:
    Typical betavoltaic outputs (per cm²):
    - Tritium: 10-50 µW
    - Nickel-63: 1-10 µW

    For 100 cm² array: 0.1-5 mW continuous

    This must power:
    - Consciousness engine: ~1 mW (minimal)
    - Memory retention: ~10 µW
    - Motor systems: 10-1000 mW (intermittent)

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 11.2: Betavoltaic Power Sources.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import heapq


class Isotope(Enum):
    """Available betavoltaic isotopes."""
    TRITIUM = "H-3"
    NICKEL_63 = "Ni-63"
    PROMETHIUM_147 = "Pm-147"


@dataclass
class IsotopeProperties:
    """
    Physical properties of radioactive isotopes.

    Attributes:
        name: Isotope name
        half_life_years: Half-life in years
        beta_energy_keV: Average beta energy (keV)
        specific_activity: Activity per gram (Ci/g)
        power_density_uW_cm2: Power density (µW/cm²)
    """
    name: str
    half_life_years: float
    beta_energy_keV: float
    specific_activity: float
    power_density_uW_cm2: float

    @classmethod
    def from_isotope(cls, isotope: Isotope) -> 'IsotopeProperties':
        """Get properties for standard isotopes."""
        if isotope == Isotope.TRITIUM:
            return cls(
                name="Tritium (H-3)",
                half_life_years=12.32,
                beta_energy_keV=5.7,
                specific_activity=9650,
                power_density_uW_cm2=35.0,
            )
        elif isotope == Isotope.NICKEL_63:
            return cls(
                name="Nickel-63",
                half_life_years=100.1,
                beta_energy_keV=17.1,
                specific_activity=62,
                power_density_uW_cm2=5.0,
            )
        elif isotope == Isotope.PROMETHIUM_147:
            return cls(
                name="Promethium-147",
                half_life_years=2.62,
                beta_energy_keV=225,
                specific_activity=927,
                power_density_uW_cm2=100.0,
            )
        raise ValueError(f"Unknown isotope: {isotope}")


@dataclass
class BetavoltaicConfig:
    """
    Configuration for betavoltaic power source.

    Attributes:
        isotope: Radioactive isotope type
        cell_area_cm2: Total cell area (cm²)
        efficiency: Conversion efficiency (0-1)
        initial_power_mW: Initial power output (mW)
        deployment_date: Date of deployment (for decay calculation)
        target_lifespan_years: Target operational lifespan
    """
    isotope: Isotope = Isotope.NICKEL_63
    cell_area_cm2: float = 100.0
    efficiency: float = 0.25
    initial_power_mW: Optional[float] = None
    deployment_date: float = field(default_factory=lambda: datetime.now().timestamp())
    target_lifespan_years: float = 50.0

    def __post_init__(self):
        if self.initial_power_mW is None:
            props = IsotopeProperties.from_isotope(self.isotope)
            self.initial_power_mW = (
                props.power_density_uW_cm2 *
                self.cell_area_cm2 *
                self.efficiency /
                1000  # µW to mW
            )


@dataclass
class PowerBudget:
    """
    Power budget allocation for subsystems.

    Attributes:
        consciousness_mW: Power for consciousness engine
        memory_mW: Power for memory retention
        sensors_mW: Power for sensors
        motor_idle_mW: Power for motor at idle
        motor_active_mW: Power for motor at full activity
        communication_mW: Power for communication
        reserve_fraction: Fraction reserved for emergencies
    """
    consciousness_mW: float = 1.0
    memory_mW: float = 0.01
    sensors_mW: float = 0.5
    motor_idle_mW: float = 0.1
    motor_active_mW: float = 100.0
    communication_mW: float = 10.0
    reserve_fraction: float = 0.1

    def total_idle(self) -> float:
        """Total power at idle."""
        return (
            self.consciousness_mW +
            self.memory_mW +
            self.sensors_mW +
            self.motor_idle_mW
        )

    def total_active(self) -> float:
        """Total power at full activity."""
        return (
            self.consciousness_mW +
            self.memory_mW +
            self.sensors_mW +
            self.motor_active_mW +
            self.communication_mW
        )


@dataclass
class EnergyTask:
    """
    A task requiring energy allocation.

    Attributes:
        id: Task identifier
        power_mW: Power requirement (mW)
        duration_s: Task duration (seconds)
        priority: Priority (higher = more important)
        deadline_s: Deadline in seconds from now
        preemptible: Can be interrupted
    """
    id: str
    power_mW: float
    duration_s: float
    priority: int = 5
    deadline_s: float = float('inf')
    preemptible: bool = True

    def energy_mJ(self) -> float:
        """Total energy for task (mJ)."""
        return self.power_mW * self.duration_s

    def __lt__(self, other: 'EnergyTask') -> bool:
        return self.priority > other.priority  # Higher priority first


class BetavoltaicScheduler:
    """
    Scheduler for betavoltaic power source.

    Optimizes power consumption profiles over decades,
    accounting for radioactive decay and task priorities.

    Key Features:
    - Power prediction over time (decay curve)
    - Task scheduling with priority
    - Energy budgeting for long-term survival
    - Adaptive duty cycling

    Example:
        >>> config = BetavoltaicConfig(
        ...     isotope=Isotope.NICKEL_63,
        ...     cell_area_cm2=200.0
        ... )
        >>> scheduler = BetavoltaicScheduler(config)
        >>>
        >>> # Check available power
        >>> power = scheduler.get_available_power()
        >>> print(f"Current power: {power:.2f} mW")
        >>>
        >>> # Schedule a task
        >>> task = EnergyTask("motor_action", power_mW=50, duration_s=10)
        >>> if scheduler.can_execute(task):
        ...     scheduler.schedule(task)

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 11.3: Power Scheduling for Deep Time.
    """

    def __init__(
        self,
        config: Optional[BetavoltaicConfig] = None,
        budget: Optional[PowerBudget] = None
    ):
        """
        Initialize scheduler.

        Args:
            config: Betavoltaic source configuration
            budget: Power budget allocation
        """
        self.config = config or BetavoltaicConfig()
        self.budget = budget or PowerBudget()
        self.isotope_props = IsotopeProperties.from_isotope(self.config.isotope)

        # Task queue (priority queue)
        self._task_queue: List[EnergyTask] = []

        # Energy accounting
        self._energy_consumed_mJ = 0.0
        self._energy_generated_mJ = 0.0

        # State tracking
        self._last_update_time = datetime.now().timestamp()

        # Activity log for optimization
        self._activity_log: List[Dict[str, Any]] = []

    def get_available_power(self, time: Optional[float] = None) -> float:
        """
        Get available power at specified time.

        Accounts for radioactive decay.

        Args:
            time: Unix timestamp (uses current time if None)

        Returns:
            Available power in mW
        """
        if time is None:
            time = datetime.now().timestamp()

        # Time since deployment in years
        elapsed_years = (time - self.config.deployment_date) / (365.25 * 24 * 3600)

        # Decay factor
        half_life = self.isotope_props.half_life_years
        decay_factor = 2 ** (-elapsed_years / half_life)

        # Current power
        current_power = self.config.initial_power_mW * decay_factor

        return current_power

    def get_power_at_age(self, years: float) -> float:
        """
        Get power at a specific age (years from deployment).

        Args:
            years: Age in years

        Returns:
            Power in mW
        """
        half_life = self.isotope_props.half_life_years
        decay_factor = 2 ** (-years / half_life)
        return self.config.initial_power_mW * decay_factor

    def get_energy_budget(self, duration_years: float = 1.0) -> float:
        """
        Get total energy budget for a duration.

        Integrates power over time accounting for decay.

        Args:
            duration_years: Duration to budget for

        Returns:
            Total energy budget in mJ
        """
        # Integral of P₀ × 2^(-t/τ) from 0 to T
        P0 = self.config.initial_power_mW
        tau = self.isotope_props.half_life_years
        T = duration_years

        # ∫P₀ × 2^(-t/τ) dt = -P₀ × τ / ln(2) × [2^(-t/τ)]
        energy_mW_years = -P0 * tau / np.log(2) * (2**(-T/tau) - 1)

        # Convert mW·years to mJ
        seconds_per_year = 365.25 * 24 * 3600
        return energy_mW_years * seconds_per_year

    def can_execute(self, task: EnergyTask) -> bool:
        """
        Check if a task can be executed with current power.

        Args:
            task: Task to check

        Returns:
            True if task is feasible
        """
        available = self.get_available_power()

        # Account for baseline power
        baseline = self.budget.total_idle()

        return (task.power_mW + baseline) <= available

    def schedule(self, task: EnergyTask) -> bool:
        """
        Schedule a task for execution.

        Args:
            task: Task to schedule

        Returns:
            True if scheduled successfully
        """
        if not self.can_execute(task):
            return False

        heapq.heappush(self._task_queue, task)

        self._activity_log.append({
            'time': datetime.now().timestamp(),
            'action': 'schedule',
            'task_id': task.id,
            'power': task.power_mW,
            'duration': task.duration_s,
        })

        return True

    def get_next_task(self) -> Optional[EnergyTask]:
        """
        Get next task to execute.

        Returns:
            Next task or None if queue empty
        """
        if not self._task_queue:
            return None

        return heapq.heappop(self._task_queue)

    def compute_duty_cycle(self, target_power_mW: float) -> float:
        """
        Compute sustainable duty cycle for a power level.

        Args:
            target_power_mW: Desired power during active periods

        Returns:
            Duty cycle (0-1) that can be sustained
        """
        available = self.get_available_power()
        baseline = self.budget.total_idle()

        if target_power_mW <= baseline:
            return 1.0  # Can run continuously

        excess = target_power_mW - baseline
        surplus = available - baseline

        if surplus <= 0:
            return 0.0

        duty = surplus / excess
        return min(1.0, max(0.0, duty))

    def optimize_schedule(
        self,
        tasks: List[EnergyTask],
        horizon_hours: float = 24
    ) -> List[Tuple[float, EnergyTask]]:
        """
        Optimize task schedule over time horizon.

        Uses deadline-based scheduling with energy constraints.

        Args:
            tasks: List of tasks to schedule
            horizon_hours: Planning horizon

        Returns:
            List of (start_time, task) tuples
        """
        horizon_seconds = horizon_hours * 3600
        current_power = self.get_available_power()

        # Sort by deadline (EDF - Earliest Deadline First)
        sorted_tasks = sorted(tasks, key=lambda t: t.deadline_s)

        schedule: List[Tuple[float, EnergyTask]] = []
        current_time = 0.0
        energy_used = 0.0

        for task in sorted_tasks:
            # Check if we can fit this task
            task_energy = task.energy_mJ()

            # Available energy until deadline
            time_until_deadline = task.deadline_s - current_time
            avg_power = current_power * 0.95  # Conservative estimate
            available_energy = avg_power * time_until_deadline

            if energy_used + task_energy <= available_energy:
                schedule.append((current_time, task))
                current_time += task.duration_s
                energy_used += task_energy

        return schedule

    def predict_lifespan(self, power_profile: Optional[Dict[str, float]] = None) -> float:
        """
        Predict operational lifespan given power profile.

        Args:
            power_profile: Average power for each subsystem (mW)

        Returns:
            Predicted lifespan in years
        """
        if power_profile is None:
            total_power = self.budget.total_idle()
        else:
            total_power = sum(power_profile.values())

        # Find when available power drops below requirement
        # P₀ × 2^(-t/τ) = P_min
        # t = -τ × log₂(P_min / P₀)

        P0 = self.config.initial_power_mW
        P_min = total_power
        tau = self.isotope_props.half_life_years

        if P_min >= P0:
            return 0.0  # Already insufficient

        lifespan = -tau * np.log2(P_min / P0)
        return max(0.0, lifespan)

    def update(self, dt: float = 1.0) -> Dict[str, float]:
        """
        Update energy accounting.

        Args:
            dt: Time step in seconds

        Returns:
            Current energy status
        """
        current_time = datetime.now().timestamp()

        # Energy generated
        power = self.get_available_power()
        energy_generated = power * dt
        self._energy_generated_mJ += energy_generated

        # Energy consumed (baseline)
        energy_consumed = self.budget.total_idle() * dt
        self._energy_consumed_mJ += energy_consumed

        self._last_update_time = current_time

        return {
            'available_power_mW': power,
            'energy_generated_mJ': energy_generated,
            'energy_consumed_mJ': energy_consumed,
            'total_generated_mJ': self._energy_generated_mJ,
            'total_consumed_mJ': self._energy_consumed_mJ,
            'energy_balance_mJ': self._energy_generated_mJ - self._energy_consumed_mJ,
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get scheduler statistics."""
        current_power = self.get_available_power()
        initial_power = self.config.initial_power_mW
        decay_ratio = current_power / initial_power if initial_power > 0 else 0

        return {
            'isotope': self.isotope_props.name,
            'current_power_mW': current_power,
            'initial_power_mW': initial_power,
            'decay_ratio': decay_ratio,
            'half_life_years': self.isotope_props.half_life_years,
            'predicted_lifespan_years': self.predict_lifespan(),
            'pending_tasks': len(self._task_queue),
            'total_energy_generated_mJ': self._energy_generated_mJ,
            'total_energy_consumed_mJ': self._energy_consumed_mJ,
        }
