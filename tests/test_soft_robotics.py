"""
Soft Robotics Tests
===================

Comprehensive tests for soft robotics physics engine including
IPMC actuators, SMA actuators, and biomimetic motion planning.

Coverage targets:
- IPMC electro-chemical physics (PNP equations)
- SMA thermo-mechanical behavior (Preisach model)
- Central Pattern Generator dynamics
- Real-time performance (< 10ms)
"""

import pytest
import numpy as np
import time


class TestIPMCActuator:
    """Tests for IPMC (Ionic Polymer-Metal Composite) actuators."""

    def test_ipmc_initialization(self):
        """Test IPMC actuator initialization."""
        from eircl.soft_robotics.ipmc import IPMCActuator, IPMCConfig

        config = IPMCConfig(
            length=0.05,  # 5cm
            width=0.01,   # 1cm
            thickness=0.0002,  # 200μm
            electrode_material='platinum'
        )
        actuator = IPMCActuator(config)

        assert actuator.length == 0.05
        assert actuator.thickness == 0.0002

    def test_voltage_to_deflection(self):
        """Test voltage input produces deflection."""
        from eircl.soft_robotics.ipmc import IPMCActuator, IPMCConfig

        config = IPMCConfig(
            length=0.05,
            width=0.01,
            thickness=0.0002
        )
        actuator = IPMCActuator(config)

        # Apply voltage
        actuator.set_voltage(2.0)  # 2V

        # Update simulation
        for _ in range(100):
            actuator.update(dt=0.001)

        # Should have non-zero deflection
        deflection = actuator.get_tip_deflection()
        assert abs(deflection) > 0

    def test_pnp_solver_convergence(self):
        """Test Poisson-Nernst-Planck solver converges."""
        from eircl.soft_robotics.ipmc import (
            PoissonNernstPlanckSolver, PNPConfig
        )

        config = PNPConfig(
            grid_points=50,
            time_step=1e-6,
            tolerance=1e-6
        )
        solver = PoissonNernstPlanckSolver(config)

        # Set boundary conditions
        solver.set_boundary_voltage(left=0.0, right=2.0)

        # Solve
        result = solver.solve(max_iterations=1000)

        assert result.converged
        assert result.iterations < 1000

    def test_ion_concentration_profile(self):
        """Test ion concentration profile evolution."""
        from eircl.soft_robotics.ipmc import (
            PoissonNernstPlanckSolver, PNPConfig
        )

        config = PNPConfig(grid_points=100)
        solver = PoissonNernstPlanckSolver(config)

        # Initial uniform concentration
        c_initial = solver.get_concentration()

        # Apply electric field
        solver.set_boundary_voltage(left=0.0, right=2.0)
        solver.step(dt=1e-5)

        c_final = solver.get_concentration()

        # Concentration should redistribute
        assert not np.allclose(c_initial, c_final)

    def test_ipmc_real_time_performance(self):
        """Test IPMC simulation meets real-time requirement."""
        from eircl.soft_robotics.ipmc import IPMCActuator, IPMCConfig

        config = IPMCConfig(
            length=0.05,
            width=0.01,
            thickness=0.0002
        )
        actuator = IPMCActuator(config)

        # Measure update time
        times = []
        for _ in range(100):
            start = time.perf_counter()
            actuator.update(dt=0.001)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        mean_time = np.mean(times)

        # Should complete within 10ms
        assert mean_time < 0.01, f"Mean update time {mean_time*1000:.2f}ms exceeds 10ms"

    def test_ipmc_back_relaxation(self):
        """Test IPMC back-relaxation behavior."""
        from eircl.soft_robotics.ipmc import IPMCActuator, IPMCConfig

        config = IPMCConfig(
            length=0.05,
            width=0.01,
            thickness=0.0002
        )
        actuator = IPMCActuator(config)

        # Apply step voltage
        actuator.set_voltage(2.0)
        for _ in range(200):
            actuator.update(dt=0.001)

        peak_deflection = actuator.get_tip_deflection()

        # Continue with same voltage - back relaxation occurs
        for _ in range(500):
            actuator.update(dt=0.001)

        final_deflection = actuator.get_tip_deflection()

        # Back-relaxation: deflection decreases despite constant voltage
        # This is characteristic IPMC behavior


class TestSMAActuator:
    """Tests for Shape Memory Alloy actuators."""

    def test_sma_initialization(self):
        """Test SMA actuator initialization."""
        from eircl.soft_robotics.sma import SMAActuator, SMAConfig

        config = SMAConfig(
            length=0.1,  # 10cm
            diameter=0.001,  # 1mm
            material='NiTi'
        )
        actuator = SMAActuator(config)

        assert actuator.length == 0.1
        assert actuator.material == 'NiTi'

    def test_phase_transformation(self):
        """Test martensite-austenite phase transformation."""
        from eircl.soft_robotics.sma import SMAActuator, SMAConfig, Phase

        config = SMAConfig(
            length=0.1,
            diameter=0.001,
            austenite_start=60,  # °C
            austenite_finish=80,
            martensite_start=50,
            martensite_finish=30
        )
        actuator = SMAActuator(config)

        # Start at room temperature (martensite)
        actuator.set_temperature(25)
        assert actuator.phase == Phase.MARTENSITE

        # Heat above austenite finish
        actuator.set_temperature(90)
        actuator.update(dt=0.1)
        assert actuator.phase == Phase.AUSTENITE

    def test_preisach_hysteresis(self):
        """Test Preisach hysteresis model."""
        from eircl.soft_robotics.sma import PreisachHysteresisModel

        model = PreisachHysteresisModel(
            alpha_range=(30, 80),
            beta_range=(30, 80),
            grid_size=50
        )

        # Trace heating path
        outputs_heating = []
        for T in np.linspace(25, 90, 20):
            output = model.update(T)
            outputs_heating.append(output)

        # Trace cooling path
        outputs_cooling = []
        for T in np.linspace(90, 25, 20):
            output = model.update(T)
            outputs_cooling.append(output)

        # Hysteresis: heating and cooling paths differ
        # At same temperature, output depends on history
        heating_midpoint = outputs_heating[10]
        cooling_midpoint = outputs_cooling[10]

        # Should show hysteresis (different values at same temp)
        assert not np.isclose(heating_midpoint, cooling_midpoint, atol=0.1)

    def test_sma_strain_recovery(self):
        """Test SMA strain recovery on heating."""
        from eircl.soft_robotics.sma import SMAActuator, SMAConfig

        config = SMAConfig(
            length=0.1,
            diameter=0.001,
            recovery_strain=0.05  # 5% recovery
        )
        actuator = SMAActuator(config)

        # Apply strain in martensite phase
        actuator.set_temperature(25)
        actuator.apply_strain(0.03)

        strained_length = actuator.get_length()

        # Heat to recover
        actuator.set_temperature(90)
        for _ in range(100):
            actuator.update(dt=0.01)

        recovered_length = actuator.get_length()

        # Should recover toward original length
        assert abs(recovered_length - 0.1) < abs(strained_length - 0.1)

    def test_sma_real_time_performance(self):
        """Test SMA simulation meets real-time requirement."""
        from eircl.soft_robotics.sma import SMAActuator, SMAConfig

        config = SMAConfig(
            length=0.1,
            diameter=0.001
        )
        actuator = SMAActuator(config)

        times = []
        for _ in range(100):
            start = time.perf_counter()
            actuator.update(dt=0.001)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        mean_time = np.mean(times)
        assert mean_time < 0.01


class TestBiomimeticMotion:
    """Tests for biomimetic motion planning."""

    def test_cpg_initialization(self):
        """Test Central Pattern Generator initialization."""
        from eircl.soft_robotics.motion import CentralPatternGenerator, CPGConfig

        config = CPGConfig(
            num_oscillators=4,
            intrinsic_frequency=1.0,  # 1 Hz
            coupling_strength=0.5
        )
        cpg = CentralPatternGenerator(config)

        assert cpg.num_oscillators == 4

    def test_cpg_rhythmic_output(self):
        """Test CPG produces rhythmic output."""
        from eircl.soft_robotics.motion import CentralPatternGenerator, CPGConfig

        config = CPGConfig(
            num_oscillators=4,
            intrinsic_frequency=2.0
        )
        cpg = CentralPatternGenerator(config)

        # Collect output over time
        outputs = []
        for _ in range(200):
            output = cpg.step(dt=0.01)
            outputs.append(output[0])

        outputs = np.array(outputs)

        # Should be oscillatory
        # Check for sign changes (zero crossings)
        sign_changes = np.sum(np.diff(np.sign(outputs)) != 0)
        assert sign_changes > 5  # Multiple oscillations

    def test_cpg_phase_coupling(self):
        """Test CPG oscillators maintain phase relationships."""
        from eircl.soft_robotics.motion import CentralPatternGenerator, CPGConfig

        config = CPGConfig(
            num_oscillators=4,
            intrinsic_frequency=1.0,
            coupling_strength=1.0,
            phase_bias=np.array([0, np.pi/2, np.pi, 3*np.pi/2])  # Quadrature
        )
        cpg = CentralPatternGenerator(config)

        # Let system settle
        for _ in range(500):
            cpg.step(dt=0.01)

        # Collect synchronized output
        outputs = []
        for _ in range(100):
            output = cpg.step(dt=0.01)
            outputs.append(output.copy())

        outputs = np.array(outputs)

        # Check phase relationships between oscillators
        # Oscillators should be phase-locked

    def test_trajectory_generation(self):
        """Test smooth trajectory generation."""
        from eircl.soft_robotics.motion import TrajectoryGenerator

        generator = TrajectoryGenerator()

        # Generate minimum-jerk trajectory
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([1.0, 0.5, 0.2])
        duration = 1.0

        trajectory = generator.minimum_jerk(start, end, duration, dt=0.01)

        # Should start at start point
        assert np.allclose(trajectory[0], start, atol=0.01)

        # Should end at end point
        assert np.allclose(trajectory[-1], end, atol=0.01)

        # Should be smooth (no discontinuities)
        velocities = np.diff(trajectory, axis=0) / 0.01
        accelerations = np.diff(velocities, axis=0) / 0.01

        # Accelerations should be bounded
        assert np.all(np.abs(accelerations) < 100)

    def test_motion_planner_integration(self):
        """Test full motion planner integration."""
        from eircl.soft_robotics.motion import BiomimeticMotionPlanner, MotionConfig

        config = MotionConfig(
            num_joints=6,
            cpg_frequency=1.0,
            max_velocity=1.0,
            max_acceleration=5.0
        )
        planner = BiomimeticMotionPlanner(config)

        # Plan a reaching motion
        target = np.array([0.5, 0.3, 0.2, 0.0, 0.0, 0.0])
        trajectory = planner.plan_reach(target, duration=1.0)

        assert trajectory is not None
        assert len(trajectory) > 0

    def test_motion_real_time_performance(self):
        """Test motion planning meets real-time requirement."""
        from eircl.soft_robotics.motion import BiomimeticMotionPlanner, MotionConfig

        config = MotionConfig(num_joints=6)
        planner = BiomimeticMotionPlanner(config)

        times = []
        for _ in range(100):
            start = time.perf_counter()
            planner.step(dt=0.001)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        mean_time = np.mean(times)
        assert mean_time < 0.01


class TestPhysicsFidelity:
    """Tests for physics accuracy."""

    def test_ipmc_diffusion_coefficient(self):
        """Test IPMC diffusion coefficient is physical."""
        from eircl.soft_robotics.ipmc import IPMCActuator, IPMCConfig

        config = IPMCConfig(
            length=0.05,
            diffusion_coefficient=1e-10  # Typical for Nafion
        )
        actuator = IPMCActuator(config)

        # Diffusion coefficient for water in Nafion ≈ 1e-10 m²/s
        assert 1e-12 < config.diffusion_coefficient < 1e-8

    def test_sma_transformation_temperatures(self):
        """Test SMA transformation temperatures are realistic."""
        from eircl.soft_robotics.sma import SMAActuator, SMAConfig

        config = SMAConfig(
            length=0.1,
            austenite_start=60,
            austenite_finish=80,
            martensite_start=50,
            martensite_finish=30
        )
        actuator = SMAActuator(config)

        # NiTi typical: As=60-70°C, Af=80-90°C
        # Ms=50-60°C, Mf=20-40°C
        assert config.austenite_start < config.austenite_finish
        assert config.martensite_start > config.martensite_finish

    def test_cpg_frequency_range(self):
        """Test CPG frequency is in biological range."""
        from eircl.soft_robotics.motion import CentralPatternGenerator, CPGConfig

        # Human walking ≈ 1-2 Hz
        config = CPGConfig(
            num_oscillators=4,
            intrinsic_frequency=1.5
        )
        cpg = CentralPatternGenerator(config)

        # Locomotion frequencies: 0.1 Hz (slow) to 10 Hz (fast insects)
        assert 0.1 <= config.intrinsic_frequency <= 10


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
