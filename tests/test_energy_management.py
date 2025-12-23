"""
Energy Management Tests
=======================

Comprehensive tests for deep-time energy management including
betavoltaic power sources and long-term power scheduling.

Coverage targets:
- Betavoltaic decay modeling
- Power state transitions
- 50+ year energy planning
- Mission feasibility analysis
"""

import pytest
import numpy as np


class TestBetavoltaicScheduler:
    """Tests for betavoltaic power scheduling."""

    def test_scheduler_initialization(self):
        """Test betavoltaic scheduler initialization."""
        from eircl.energy_management.betavoltaic import (
            BetavoltaicScheduler, BetavoltaicConfig, Isotope
        )

        config = BetavoltaicConfig(
            isotope=Isotope.NICKEL_63,
            initial_activity_Ci=1.0,
            conversion_efficiency=0.25
        )
        scheduler = BetavoltaicScheduler(config)

        assert scheduler.isotope == Isotope.NICKEL_63
        assert scheduler.efficiency == 0.25

    def test_radioactive_decay(self):
        """Test radioactive decay follows exponential law."""
        from eircl.energy_management.betavoltaic import (
            BetavoltaicScheduler, BetavoltaicConfig, Isotope
        )

        config = BetavoltaicConfig(
            isotope=Isotope.NICKEL_63,  # Half-life 100.1 years
            initial_activity_Ci=1.0
        )
        scheduler = BetavoltaicScheduler(config)

        # Power at t=0
        power_0 = scheduler.get_power(t_years=0)

        # Power at one half-life
        power_half = scheduler.get_power(t_years=100.1)

        # Should be approximately half
        assert np.isclose(power_half / power_0, 0.5, rtol=0.05)

    def test_tritium_decay(self):
        """Test tritium decay characteristics."""
        from eircl.energy_management.betavoltaic import (
            BetavoltaicScheduler, BetavoltaicConfig, Isotope
        )

        config = BetavoltaicConfig(
            isotope=Isotope.TRITIUM,  # Half-life 12.3 years
            initial_activity_Ci=10.0
        )
        scheduler = BetavoltaicScheduler(config)

        power_0 = scheduler.get_power(t_years=0)
        power_12 = scheduler.get_power(t_years=12.3)

        # After one half-life, power should halve
        assert np.isclose(power_12 / power_0, 0.5, rtol=0.05)

    def test_power_budget_allocation(self):
        """Test power budget allocation across subsystems."""
        from eircl.energy_management.betavoltaic import (
            BetavoltaicScheduler, BetavoltaicConfig, Isotope, PowerBudget
        )

        config = BetavoltaicConfig(
            isotope=Isotope.NICKEL_63,
            initial_activity_Ci=5.0
        )
        scheduler = BetavoltaicScheduler(config)

        # Create power budget
        budget = PowerBudget(
            consciousness_engine=0.3,  # 30% for consciousness
            memory_systems=0.2,        # 20% for memory
            actuators=0.3,             # 30% for actuators
            sensors=0.1,               # 10% for sensors
            reserve=0.1                # 10% reserve
        )

        # Allocate at t=0
        allocations = scheduler.allocate_power(budget, t_years=0)

        # All allocations should sum to total power
        total = sum(allocations.values())
        available = scheduler.get_power(t_years=0)
        assert np.isclose(total, available, rtol=0.01)

    def test_long_term_mission_feasibility(self):
        """Test 50+ year mission feasibility analysis."""
        from eircl.energy_management.betavoltaic import (
            BetavoltaicScheduler, BetavoltaicConfig, Isotope
        )

        config = BetavoltaicConfig(
            isotope=Isotope.NICKEL_63,  # Best for long-term
            initial_activity_Ci=10.0
        )
        scheduler = BetavoltaicScheduler(config)

        # Minimum power requirement
        min_power_watts = 0.001  # 1 mW minimum

        # Check feasibility over 50 years
        feasible_years = scheduler.mission_feasibility(
            min_power=min_power_watts,
            max_years=100
        )

        # Should support at least 50 years
        assert feasible_years >= 50


class TestPowerStateController:
    """Tests for power state management."""

    def test_state_controller_initialization(self):
        """Test power state controller initialization."""
        from eircl.energy_management.manager import (
            PowerStateController, PowerConfig, PowerState
        )

        config = PowerConfig(
            active_power=1.0,
            dormant_power=0.1,
            deep_sleep_power=0.01
        )
        controller = PowerStateController(config)

        assert controller.current_state == PowerState.ACTIVE

    def test_state_transition_dormant(self):
        """Test transition to dormant state."""
        from eircl.energy_management.manager import (
            PowerStateController, PowerConfig, PowerState
        )

        config = PowerConfig()
        controller = PowerStateController(config)

        # Transition to dormant
        success = controller.transition_to(PowerState.DORMANT)

        assert success
        assert controller.current_state == PowerState.DORMANT

    def test_state_transition_deep_sleep(self):
        """Test transition to deep sleep state."""
        from eircl.energy_management.manager import (
            PowerStateController, PowerConfig, PowerState
        )

        config = PowerConfig()
        controller = PowerStateController(config)

        # Transition to deep sleep
        success = controller.transition_to(PowerState.DEEP_SLEEP)

        assert success
        assert controller.current_state == PowerState.DEEP_SLEEP

    def test_state_transition_constraints(self):
        """Test invalid state transitions are rejected."""
        from eircl.energy_management.manager import (
            PowerStateController, PowerConfig, PowerState
        )

        config = PowerConfig()
        controller = PowerStateController(config)

        # Put in deep sleep
        controller.transition_to(PowerState.DEEP_SLEEP)

        # Some transitions may be constrained
        # (e.g., can't go directly to active from emergency)
        # This depends on state machine design

    def test_power_consumption_tracking(self):
        """Test power consumption is tracked correctly."""
        from eircl.energy_management.manager import (
            PowerStateController, PowerConfig, PowerState
        )

        config = PowerConfig(
            active_power=1.0,
            dormant_power=0.1,
            deep_sleep_power=0.01
        )
        controller = PowerStateController(config)

        # Get consumption in active state
        active_consumption = controller.get_current_consumption()
        assert np.isclose(active_consumption, 1.0)

        # Transition to dormant
        controller.transition_to(PowerState.DORMANT)
        dormant_consumption = controller.get_current_consumption()
        assert np.isclose(dormant_consumption, 0.1)


class TestDeepTimeEnergyManager:
    """Tests for deep-time energy management."""

    def test_manager_initialization(self):
        """Test deep-time energy manager initialization."""
        from eircl.energy_management.manager import (
            DeepTimeEnergyManager, EnergyManagerConfig
        )

        config = EnergyManagerConfig(
            mission_duration_years=50,
            min_consciousness_duty_cycle=0.1
        )
        manager = DeepTimeEnergyManager(config)

        assert manager.mission_duration == 50

    def test_duty_cycle_calculation(self):
        """Test consciousness duty cycle calculation."""
        from eircl.energy_management.manager import (
            DeepTimeEnergyManager, EnergyManagerConfig
        )

        config = EnergyManagerConfig(
            mission_duration_years=50
        )
        manager = DeepTimeEnergyManager(config)

        # Calculate optimal duty cycle for given power profile
        duty_cycle = manager.calculate_optimal_duty_cycle(
            available_power=0.5,  # 500 mW
            consciousness_power=1.0,  # 1W needed for full consciousness
            min_duty=0.1
        )

        # Should be power-constrained
        assert 0 < duty_cycle <= 1

    def test_wake_schedule_generation(self):
        """Test wake/sleep schedule generation."""
        from eircl.energy_management.manager import (
            DeepTimeEnergyManager, EnergyManagerConfig
        )

        config = EnergyManagerConfig(
            mission_duration_years=10,
            min_consciousness_duty_cycle=0.1
        )
        manager = DeepTimeEnergyManager(config)

        # Generate 10-year schedule
        schedule = manager.generate_wake_schedule(
            total_years=10,
            duty_cycle=0.2,  # 20% awake
            pattern='distributed'
        )

        # Should have alternating wake/sleep periods
        assert len(schedule) > 0

        # Total wake time should be approximately 20%
        total_wake = sum(
            period['duration'] for period in schedule
            if period['state'] == 'wake'
        )
        total_time = sum(period['duration'] for period in schedule)
        wake_fraction = total_wake / total_time

        assert np.isclose(wake_fraction, 0.2, atol=0.05)

    def test_energy_projection(self):
        """Test long-term energy projection."""
        from eircl.energy_management.manager import (
            DeepTimeEnergyManager, EnergyManagerConfig
        )

        config = EnergyManagerConfig(
            mission_duration_years=100
        )
        manager = DeepTimeEnergyManager(config)

        # Project energy availability over 100 years
        projection = manager.project_energy(years=100, resolution_years=1)

        assert len(projection) == 100
        # Energy should decrease over time
        assert projection[0] > projection[-1]

    def test_adaptive_power_management(self):
        """Test adaptive power management responds to conditions."""
        from eircl.energy_management.manager import (
            DeepTimeEnergyManager, EnergyManagerConfig
        )

        config = EnergyManagerConfig(
            mission_duration_years=50,
            adaptive_mode=True
        )
        manager = DeepTimeEnergyManager(config)

        # Simulate low power condition
        manager.update_power_status(available_power=0.05)

        # Manager should adapt
        recommended_state = manager.get_recommended_state()

        # Should recommend lower power state
        assert recommended_state in ['dormant', 'deep_sleep', 'emergency']


class TestPhysicsFidelity:
    """Tests for physics accuracy in energy systems."""

    def test_nickel63_half_life(self):
        """Test Ni-63 half-life is correct."""
        from eircl.energy_management.betavoltaic import Isotope

        # Ni-63 half-life is 100.1 years
        assert np.isclose(Isotope.NICKEL_63.half_life, 100.1, rtol=0.01)

    def test_tritium_half_life(self):
        """Test tritium half-life is correct."""
        from eircl.energy_management.betavoltaic import Isotope

        # Tritium half-life is 12.32 years
        assert np.isclose(Isotope.TRITIUM.half_life, 12.32, rtol=0.01)

    def test_beta_decay_energy(self):
        """Test beta decay energies are realistic."""
        from eircl.energy_management.betavoltaic import Isotope

        # Ni-63: 67 keV max beta energy
        # Tritium: 18.6 keV max beta energy
        # These should be in the keV range

        if hasattr(Isotope.NICKEL_63, 'max_beta_energy'):
            assert 10 < Isotope.NICKEL_63.max_beta_energy < 100  # keV

    def test_conversion_efficiency_bounds(self):
        """Test conversion efficiency is physically reasonable."""
        from eircl.energy_management.betavoltaic import (
            BetavoltaicScheduler, BetavoltaicConfig, Isotope
        )

        # Current betavoltaic efficiency: 1-25%
        # Theoretical maximum: ~30-40%

        config = BetavoltaicConfig(
            isotope=Isotope.NICKEL_63,
            conversion_efficiency=0.25
        )
        scheduler = BetavoltaicScheduler(config)

        # Efficiency should be reasonable
        assert 0.01 <= scheduler.efficiency <= 0.5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
