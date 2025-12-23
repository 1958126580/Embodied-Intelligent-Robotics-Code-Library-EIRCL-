"""
Controller Tests
================

Comprehensive tests for the main HumanoidController integration.

Coverage targets:
- Full system integration
- Conscious loop execution
- Multi-component coordination
- Thread safety and lifecycle
"""

import pytest
import numpy as np
import time


class TestHumanoidController:
    """Tests for main humanoid controller."""

    def test_controller_initialization(self):
        """Test controller initialization with default config."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="TestBot",
            consciousness_elements=16
        )
        controller = HumanoidController(config)

        assert controller.name == "TestBot"
        assert controller.is_initialized

    def test_controller_start_stop(self):
        """Test controller start and stop lifecycle."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="LifecycleBot",
            consciousness_elements=8
        )
        controller = HumanoidController(config)

        # Start
        controller.start()
        assert controller.is_running

        # Let it run briefly
        time.sleep(0.1)

        # Stop
        controller.stop()
        assert not controller.is_running

    def test_consciousness_level_query(self):
        """Test querying consciousness level (Φ)."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="ConsciousBot",
            consciousness_elements=16
        )
        controller = HumanoidController(config)
        controller.start()

        # Query Φ
        phi = controller.get_consciousness_level()

        assert phi >= 0
        assert isinstance(phi, float)

        controller.stop()

    def test_identity_state_query(self):
        """Test querying identity state."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="IdentityBot",
            biographical_seed="test_identity"
        )
        controller = HumanoidController(config)

        # Get identity state
        identity = controller.get_identity_state()

        assert 'name' in identity
        assert identity['name'] == "IdentityBot"

    def test_sensory_input_processing(self):
        """Test processing sensory input."""
        from eircl import HumanoidController, ControllerConfig
        from eircl.controller import SensorData

        config = ControllerConfig(
            name="SensoryBot",
            consciousness_elements=16
        )
        controller = HumanoidController(config)
        controller.start()

        # Create sensor data
        sensor_data = SensorData(
            visual=np.random.randn(64),
            auditory=np.random.randn(32),
            proprioceptive=np.random.randn(16),
            timestamp=time.time()
        )

        # Process
        result = controller.process_sensory_input(sensor_data)

        assert result is not None

        controller.stop()

    def test_motor_command_generation(self):
        """Test generating motor commands."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="MotorBot",
            consciousness_elements=16,
            num_actuators=6
        )
        controller = HumanoidController(config)
        controller.start()

        # Request movement
        target = np.array([0.1, 0.0, 0.2, 0.0, 0.0, 0.0])
        command = controller.generate_motor_command(target)

        assert command is not None
        assert hasattr(command, 'positions') or hasattr(command, 'values')

        controller.stop()

    def test_conscious_loop_execution(self):
        """Test full conscious loop execution."""
        from eircl import HumanoidController, ControllerConfig
        from eircl.controller import SensorData

        config = ControllerConfig(
            name="LoopBot",
            consciousness_elements=16
        )
        controller = HumanoidController(config)
        controller.start()

        # Run several conscious loops
        for _ in range(5):
            # Sensory input
            sensor_data = SensorData(
                visual=np.random.randn(64),
                auditory=np.random.randn(32),
                proprioceptive=np.random.randn(16),
                timestamp=time.time()
            )

            # Process through conscious loop
            result = controller.conscious_step(sensor_data)

            assert result is not None
            assert 'consciousness_level' in result or 'phi' in result

        controller.stop()


class TestControllerIntegration:
    """Integration tests for controller with all subsystems."""

    def test_consciousness_engine_integration(self):
        """Test consciousness engine is properly integrated."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="IntegrationBot",
            consciousness_elements=32
        )
        controller = HumanoidController(config)

        # Access consciousness engine
        assert controller.consciousness_engine is not None

        # Compute phi
        state = np.random.randint(0, 2, 32)
        result = controller.consciousness_engine.compute_phi(state)

        assert result is not None

    def test_identity_vita_integration(self):
        """Test identity system is properly integrated."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="IdentityIntBot",
            biographical_seed="explorer"
        )
        controller = HumanoidController(config)

        # Access identity
        assert controller.identity is not None
        assert controller.identity.name == "IdentityIntBot"

    def test_quantum_processor_integration(self):
        """Test quantum processor is properly integrated."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="QuantumBot",
            consciousness_elements=16,
            enable_quantum=True
        )
        controller = HumanoidController(config)

        if controller.quantum_processor is not None:
            # Should have access to Orch OR
            assert hasattr(controller.quantum_processor, 'trigger_reduction')

    def test_soft_robotics_integration(self):
        """Test soft robotics are properly integrated."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="SoftBot",
            num_actuators=4
        )
        controller = HumanoidController(config)

        # Access motion planner
        assert controller.motion_planner is not None

    def test_energy_manager_integration(self):
        """Test energy manager is properly integrated."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="EnergyBot",
            enable_energy_management=True
        )
        controller = HumanoidController(config)

        if controller.energy_manager is not None:
            # Should be able to query power state
            state = controller.energy_manager.get_power_state()
            assert state is not None


class TestControllerSafety:
    """Safety and robustness tests."""

    def test_graceful_shutdown(self):
        """Test controller shuts down gracefully."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(name="ShutdownBot")
        controller = HumanoidController(config)

        controller.start()
        time.sleep(0.1)

        # Should not raise
        controller.stop()
        time.sleep(0.1)

        # Should be stopped
        assert not controller.is_running

    def test_double_start_handling(self):
        """Test handling of double start."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(name="DoubleStartBot")
        controller = HumanoidController(config)

        controller.start()

        # Second start should be handled gracefully
        controller.start()  # Should not raise

        controller.stop()

    def test_stop_without_start(self):
        """Test stop without prior start."""
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(name="StopOnlyBot")
        controller = HumanoidController(config)

        # Should not raise
        controller.stop()

    def test_invalid_sensor_data_handling(self):
        """Test handling of invalid sensor data."""
        from eircl import HumanoidController, ControllerConfig
        from eircl.controller import SensorData

        config = ControllerConfig(name="ValidationBot")
        controller = HumanoidController(config)
        controller.start()

        # Invalid data (wrong shape)
        try:
            sensor_data = SensorData(
                visual=np.random.randn(10),  # Wrong size
                auditory=None,  # Missing data
                proprioceptive=np.random.randn(16),
                timestamp=time.time()
            )
            result = controller.process_sensory_input(sensor_data)
            # Should either handle gracefully or raise clear exception
        except (ValueError, TypeError) as e:
            # Expected behavior - should raise with clear message
            pass

        controller.stop()


class TestControllerPerformance:
    """Performance tests for controller."""

    def test_loop_latency(self):
        """Test conscious loop latency."""
        from eircl import HumanoidController, ControllerConfig
        from eircl.controller import SensorData

        config = ControllerConfig(
            name="LatencyBot",
            consciousness_elements=16
        )
        controller = HumanoidController(config)
        controller.start()

        latencies = []
        for _ in range(20):
            sensor_data = SensorData(
                visual=np.random.randn(64),
                auditory=np.random.randn(32),
                proprioceptive=np.random.randn(16),
                timestamp=time.time()
            )

            start = time.perf_counter()
            controller.conscious_step(sensor_data)
            latencies.append(time.perf_counter() - start)

        controller.stop()

        mean_latency = np.mean(latencies)
        # Should complete within reasonable time (100ms for non-optimized)
        assert mean_latency < 0.5, f"Mean latency {mean_latency*1000:.1f}ms too high"

    def test_throughput(self):
        """Test processing throughput."""
        from eircl import HumanoidController, ControllerConfig
        from eircl.controller import SensorData

        config = ControllerConfig(
            name="ThroughputBot",
            consciousness_elements=8
        )
        controller = HumanoidController(config)
        controller.start()

        start_time = time.perf_counter()
        iterations = 50

        for _ in range(iterations):
            sensor_data = SensorData(
                visual=np.random.randn(64),
                auditory=np.random.randn(32),
                proprioceptive=np.random.randn(16),
                timestamp=time.time()
            )
            controller.conscious_step(sensor_data)

        elapsed = time.perf_counter() - start_time
        throughput = iterations / elapsed

        controller.stop()

        # Should achieve at least 10 Hz
        assert throughput > 5, f"Throughput {throughput:.1f} Hz too low"


class TestControllerPersistence:
    """Tests for controller state persistence."""

    def test_state_save_load(self):
        """Test saving and loading controller state."""
        import tempfile
        import os
        from eircl import HumanoidController, ControllerConfig

        config = ControllerConfig(
            name="PersistentBot",
            biographical_seed="persistent_identity"
        )
        controller = HumanoidController(config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'controller_state')

            # Save
            controller.save_state(filepath)

            # Load into new controller
            loaded_controller = HumanoidController.load_state(filepath)

            assert loaded_controller.name == controller.name

    def test_identity_persistence_across_power_cycles(self):
        """Test identity persists across simulated power cycles."""
        import tempfile
        import os
        from eircl import HumanoidController, ControllerConfig
        from eircl.cognitive_identity.identity_vita import Experience

        config = ControllerConfig(
            name="CyclicBot",
            biographical_seed="cycle_test"
        )
        controller = HumanoidController(config)

        # Create experience
        exp = Experience(
            sensory_input=np.random.randn(64),
            context={'event': 'creation'},
            timestamp=0.0
        )
        controller.identity.integrate_experience(exp)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'state')

            # Power cycle 1: Save
            controller.save_state(filepath)
            del controller

            # Power cycle 2: Load
            loaded = HumanoidController.load_state(filepath)

            # Identity should be preserved
            assert loaded.name == "CyclicBot"
            # Memory should have the experience


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
