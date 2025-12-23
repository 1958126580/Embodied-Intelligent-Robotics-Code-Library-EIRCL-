"""
Deep-Time Energy Manager
========================

Manages power states and long-term energy strategy for humanoid
robots with lifespans exceeding 50 years.

Power States:
    - ACTIVE: Full consciousness and motor function
    - DORMANT: Reduced consciousness, minimal motor
    - DEEP_SLEEP: Near-zero power, memory preserved
    - EMERGENCY: Critical power, survival mode

State Transitions:
    ACTIVE → DORMANT: Power below threshold or scheduled
    DORMANT → ACTIVE: Trigger event or scheduled wake
    DORMANT → DEEP_SLEEP: Extended low power
    DEEP_SLEEP → DORMANT: Scheduled wake or external trigger
    Any → EMERGENCY: Critical power level

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 11.4: Power State Management.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class PowerState(Enum):
    """Robot power states."""
    ACTIVE = "active"
    DORMANT = "dormant"
    DEEP_SLEEP = "deep_sleep"
    EMERGENCY = "emergency"
    SHUTDOWN = "shutdown"


@dataclass
class PowerStateConfig:
    """
    Configuration for power state thresholds.

    Attributes:
        active_power_mW: Power consumption in ACTIVE state
        dormant_power_mW: Power consumption in DORMANT state
        sleep_power_mW: Power consumption in DEEP_SLEEP state
        emergency_power_mW: Power consumption in EMERGENCY state
        active_threshold: Minimum power ratio for ACTIVE (vs max power)
        dormant_threshold: Minimum power ratio for DORMANT
        emergency_threshold: Power ratio triggering EMERGENCY
        wake_latency_s: Time to transition from SLEEP to ACTIVE
        dormant_latency_s: Time to transition from DORMANT to ACTIVE
    """
    active_power_mW: float = 50.0
    dormant_power_mW: float = 2.0
    sleep_power_mW: float = 0.01
    emergency_power_mW: float = 0.1
    active_threshold: float = 0.8
    dormant_threshold: float = 0.3
    emergency_threshold: float = 0.1
    wake_latency_s: float = 60.0
    dormant_latency_s: float = 5.0


@dataclass
class WakeEvent:
    """
    An event that can trigger wake from sleep.

    Attributes:
        event_type: Type of wake event
        timestamp: Scheduled time (for scheduled events)
        priority: Event priority
        data: Additional event data
    """
    event_type: str  # 'scheduled', 'external', 'threshold', 'emergency'
    timestamp: float = 0.0
    priority: int = 5
    data: Dict[str, Any] = field(default_factory=dict)


class PowerStateController:
    """
    Controls transitions between power states.

    Manages the state machine for robot power states,
    handling transitions based on power availability
    and external triggers.

    Example:
        >>> config = PowerStateConfig()
        >>> controller = PowerStateController(config)
        >>>
        >>> # Check current state
        >>> print(f"State: {controller.state.value}")
        >>>
        >>> # Transition to dormant
        >>> controller.transition_to(PowerState.DORMANT)
        >>>
        >>> # Schedule wake
        >>> controller.schedule_wake(wake_time, reason="check_sensors")

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 11.4.2: State Machine Implementation.
    """

    def __init__(
        self,
        config: Optional[PowerStateConfig] = None,
        state_change_callback: Optional[Callable[[PowerState, PowerState], None]] = None
    ):
        """
        Initialize controller.

        Args:
            config: Power state configuration
            state_change_callback: Called on state transitions
        """
        self.config = config or PowerStateConfig()
        self._callback = state_change_callback

        # Current state
        self._state = PowerState.ACTIVE
        self._state_entry_time = datetime.now().timestamp()

        # Scheduled events
        self._wake_events: List[WakeEvent] = []

        # State history
        self._state_history: List[Dict[str, Any]] = []

        # Time in each state
        self._time_in_state: Dict[PowerState, float] = {
            state: 0.0 for state in PowerState
        }

    @property
    def state(self) -> PowerState:
        """Current power state."""
        return self._state

    def get_power_consumption(self) -> float:
        """Get power consumption for current state (mW)."""
        if self._state == PowerState.ACTIVE:
            return self.config.active_power_mW
        elif self._state == PowerState.DORMANT:
            return self.config.dormant_power_mW
        elif self._state == PowerState.DEEP_SLEEP:
            return self.config.sleep_power_mW
        elif self._state == PowerState.EMERGENCY:
            return self.config.emergency_power_mW
        else:
            return 0.0

    def transition_to(self, new_state: PowerState, reason: str = "") -> bool:
        """
        Transition to a new power state.

        Args:
            new_state: Target state
            reason: Reason for transition

        Returns:
            True if transition successful
        """
        old_state = self._state
        current_time = datetime.now().timestamp()

        # Validate transition
        if not self._is_valid_transition(old_state, new_state):
            return False

        # Update time tracking
        time_in_old = current_time - self._state_entry_time
        self._time_in_state[old_state] += time_in_old

        # Execute transition
        self._state = new_state
        self._state_entry_time = current_time

        # Record history
        self._state_history.append({
            'from_state': old_state.value,
            'to_state': new_state.value,
            'time': current_time,
            'reason': reason,
            'duration_in_old': time_in_old,
        })

        # Callback
        if self._callback:
            self._callback(old_state, new_state)

        return True

    def _is_valid_transition(
        self,
        from_state: PowerState,
        to_state: PowerState
    ) -> bool:
        """Check if state transition is valid."""
        # Define valid transitions
        valid_transitions = {
            PowerState.ACTIVE: [PowerState.DORMANT, PowerState.EMERGENCY, PowerState.SHUTDOWN],
            PowerState.DORMANT: [PowerState.ACTIVE, PowerState.DEEP_SLEEP, PowerState.EMERGENCY],
            PowerState.DEEP_SLEEP: [PowerState.DORMANT, PowerState.EMERGENCY],
            PowerState.EMERGENCY: [PowerState.DORMANT, PowerState.SHUTDOWN],
            PowerState.SHUTDOWN: [],  # No transitions from shutdown
        }

        return to_state in valid_transitions.get(from_state, [])

    def schedule_wake(
        self,
        wake_time: float,
        reason: str = "scheduled",
        priority: int = 5
    ) -> None:
        """
        Schedule a wake event.

        Args:
            wake_time: Unix timestamp to wake
            reason: Reason for wake
            priority: Event priority
        """
        event = WakeEvent(
            event_type='scheduled',
            timestamp=wake_time,
            priority=priority,
            data={'reason': reason},
        )
        self._wake_events.append(event)
        self._wake_events.sort(key=lambda e: e.timestamp)

    def check_wake_events(self) -> Optional[WakeEvent]:
        """
        Check for pending wake events.

        Returns:
            Wake event if triggered, None otherwise
        """
        if not self._wake_events:
            return None

        current_time = datetime.now().timestamp()

        # Check first event (sorted by time)
        if self._wake_events[0].timestamp <= current_time:
            return self._wake_events.pop(0)

        return None

    def update(
        self,
        available_power_ratio: float,
        dt: float = 1.0
    ) -> Dict[str, Any]:
        """
        Update power state based on conditions.

        Args:
            available_power_ratio: Ratio of available to max power
            dt: Time step

        Returns:
            Status information
        """
        # Check for wake events
        wake_event = self.check_wake_events()
        if wake_event and self._state in [PowerState.DORMANT, PowerState.DEEP_SLEEP]:
            if wake_event.priority >= 5:
                self.transition_to(PowerState.ACTIVE, reason=wake_event.data.get('reason', ''))

        # Check power thresholds
        if available_power_ratio < self.config.emergency_threshold:
            if self._state != PowerState.EMERGENCY:
                self.transition_to(PowerState.EMERGENCY, reason="critical_power")

        elif available_power_ratio < self.config.dormant_threshold:
            if self._state == PowerState.ACTIVE:
                self.transition_to(PowerState.DORMANT, reason="low_power")

        elif available_power_ratio >= self.config.active_threshold:
            if self._state == PowerState.DORMANT:
                self.transition_to(PowerState.ACTIVE, reason="power_restored")

        return {
            'state': self._state.value,
            'power_consumption_mW': self.get_power_consumption(),
            'time_in_state': datetime.now().timestamp() - self._state_entry_time,
            'pending_wake_events': len(self._wake_events),
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get state controller statistics."""
        current_time = datetime.now().timestamp()

        # Update current state time
        time_in_current = current_time - self._state_entry_time

        time_stats = self._time_in_state.copy()
        time_stats[self._state] += time_in_current

        total_time = sum(time_stats.values())
        if total_time > 0:
            time_fractions = {
                state.value: t / total_time
                for state, t in time_stats.items()
            }
        else:
            time_fractions = {}

        return {
            'current_state': self._state.value,
            'time_in_state_s': time_in_current,
            'time_distribution': time_fractions,
            'state_transitions': len(self._state_history),
            'pending_wake_events': len(self._wake_events),
        }


@dataclass
class EnergyManagerConfig:
    """
    Configuration for deep-time energy manager.

    Attributes:
        target_lifespan_years: Target operational lifespan
        power_state_config: Power state controller config
        prediction_horizon_years: Horizon for energy prediction
        optimization_interval_hours: Interval for re-optimization
    """
    target_lifespan_years: float = 50.0
    power_state_config: Optional[PowerStateConfig] = None
    prediction_horizon_years: float = 5.0
    optimization_interval_hours: float = 24.0


class DeepTimeEnergyManager:
    """
    Manages energy strategy over decades.

    Integrates betavoltaic scheduling with power state control
    for long-term robot survival.

    Capabilities:
    - Multi-decade energy planning
    - Adaptive power state selection
    - Activity scheduling for longevity
    - Emergency power conservation

    Example:
        >>> from eircl.energy_management.betavoltaic import BetavoltaicScheduler
        >>> scheduler = BetavoltaicScheduler()
        >>> manager = DeepTimeEnergyManager(scheduler=scheduler)
        >>>
        >>> # Get recommended power state
        >>> state = manager.recommend_power_state()
        >>>
        >>> # Plan activity schedule
        >>> schedule = manager.plan_activity_schedule(horizon_days=7)

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 11.5: Long-Term Energy Strategy.
    """

    def __init__(
        self,
        config: Optional[EnergyManagerConfig] = None,
        scheduler: Optional[Any] = None  # BetavoltaicScheduler
    ):
        """
        Initialize energy manager.

        Args:
            config: Manager configuration
            scheduler: Betavoltaic power scheduler
        """
        self.config = config or EnergyManagerConfig()

        # Power state controller
        self.state_controller = PowerStateController(
            self.config.power_state_config
        )

        # Power scheduler (set later if not provided)
        self._scheduler = scheduler

        # Energy tracking
        self._energy_consumed_mJ = 0.0
        self._energy_budget_mJ = 0.0

        # Activity planning
        self._activity_schedule: List[Dict[str, Any]] = []
        self._last_optimization_time = 0.0

        # Mission profile
        self._mission_profile: Dict[str, float] = {
            'consciousness_fraction': 0.3,
            'motor_fraction': 0.1,
            'sensing_fraction': 0.2,
            'idle_fraction': 0.4,
        }

    def set_scheduler(self, scheduler: Any) -> None:
        """Set the betavoltaic scheduler."""
        self._scheduler = scheduler

    def recommend_power_state(self) -> PowerState:
        """
        Recommend optimal power state based on conditions.

        Returns:
            Recommended power state
        """
        if self._scheduler is None:
            return PowerState.DORMANT

        # Get current power availability
        available_power = self._scheduler.get_available_power()
        initial_power = self._scheduler.config.initial_power_mW

        if initial_power <= 0:
            return PowerState.EMERGENCY

        power_ratio = available_power / initial_power

        # Get lifespan prediction
        predicted_lifespan = self._scheduler.predict_lifespan()
        target_lifespan = self.config.target_lifespan_years

        # Decision logic
        if power_ratio < 0.1:
            return PowerState.EMERGENCY
        elif predicted_lifespan < target_lifespan * 0.5:
            # Running low, conserve
            return PowerState.DORMANT
        elif power_ratio > 0.8:
            return PowerState.ACTIVE
        else:
            return PowerState.DORMANT

    def plan_activity_schedule(
        self,
        horizon_days: float = 7
    ) -> List[Dict[str, Any]]:
        """
        Plan activity schedule for horizon.

        Optimizes when to be ACTIVE vs DORMANT for longevity.

        Args:
            horizon_days: Planning horizon in days

        Returns:
            List of scheduled activities
        """
        if self._scheduler is None:
            return []

        horizon_hours = horizon_days * 24
        schedule = []

        # Get sustainable duty cycle
        active_power = self.state_controller.config.active_power_mW
        duty_cycle = self._scheduler.compute_duty_cycle(active_power)

        # Schedule active periods
        period_hours = 1.0  # 1 hour periods
        num_periods = int(horizon_hours / period_hours)

        active_periods = int(num_periods * duty_cycle)

        for i in range(num_periods):
            start_hour = i * period_hours
            if i < active_periods:
                schedule.append({
                    'start_hour': start_hour,
                    'duration_hours': period_hours,
                    'state': PowerState.ACTIVE.value,
                })
            else:
                schedule.append({
                    'start_hour': start_hour,
                    'duration_hours': period_hours,
                    'state': PowerState.DORMANT.value,
                })

        self._activity_schedule = schedule
        return schedule

    def compute_mission_feasibility(
        self,
        mission_profile: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Check if a mission profile is feasible for target lifespan.

        Args:
            mission_profile: Fraction of time in each mode

        Returns:
            Feasibility analysis
        """
        if self._scheduler is None:
            return {'feasible': False, 'reason': 'No scheduler'}

        # Compute average power for mission profile
        config = self.state_controller.config
        avg_power = (
            mission_profile.get('consciousness_fraction', 0) * config.active_power_mW +
            mission_profile.get('motor_fraction', 0) * config.active_power_mW +
            mission_profile.get('sensing_fraction', 0) * config.dormant_power_mW +
            mission_profile.get('idle_fraction', 0) * config.sleep_power_mW
        )

        # Predict lifespan
        lifespan = self._scheduler.predict_lifespan({'average': avg_power})

        feasible = lifespan >= self.config.target_lifespan_years

        return {
            'feasible': feasible,
            'average_power_mW': avg_power,
            'predicted_lifespan_years': lifespan,
            'target_lifespan_years': self.config.target_lifespan_years,
            'margin_years': lifespan - self.config.target_lifespan_years,
        }

    def update(self, dt: float = 1.0) -> Dict[str, Any]:
        """
        Update energy management.

        Args:
            dt: Time step in seconds

        Returns:
            Current status
        """
        # Update scheduler if available
        if self._scheduler:
            scheduler_status = self._scheduler.update(dt)
            available_power = scheduler_status['available_power_mW']
            initial_power = self._scheduler.config.initial_power_mW
            power_ratio = available_power / initial_power if initial_power > 0 else 0
        else:
            power_ratio = 0.5

        # Update state controller
        state_status = self.state_controller.update(power_ratio, dt)

        # Track energy consumption
        power_consumed = self.state_controller.get_power_consumption()
        energy_consumed = power_consumed * dt
        self._energy_consumed_mJ += energy_consumed

        return {
            'power_state': state_status['state'],
            'power_consumption_mW': power_consumed,
            'power_ratio': power_ratio,
            'total_energy_consumed_mJ': self._energy_consumed_mJ,
            'recommended_state': self.recommend_power_state().value,
        }

    def get_energy_forecast(
        self,
        years_ahead: float = 10.0
    ) -> Dict[str, List[float]]:
        """
        Get energy forecast for future years.

        Args:
            years_ahead: Years to forecast

        Returns:
            Forecast data
        """
        if self._scheduler is None:
            return {'years': [], 'power_mW': [], 'lifespan_estimate': []}

        years = np.linspace(0, years_ahead, 100)
        powers = [self._scheduler.get_power_at_age(y) for y in years]

        return {
            'years': years.tolist(),
            'power_mW': powers,
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive energy management statistics."""
        state_stats = self.state_controller.get_statistics()

        if self._scheduler:
            scheduler_stats = self._scheduler.get_statistics()
            recommended = self.recommend_power_state().value
        else:
            scheduler_stats = {}
            recommended = "unknown"

        return {
            'state_controller': state_stats,
            'scheduler': scheduler_stats,
            'total_energy_consumed_mJ': self._energy_consumed_mJ,
            'recommended_state': recommended,
            'mission_profile': self._mission_profile,
        }
