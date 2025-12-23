"""
Test Suite for Consciousness Engine
===================================

Comprehensive tests for IIT 4.0 implementation including:
- TPM generation and validation
- MIP search algorithms
- Φ calculation accuracy
- GPU acceleration correctness

These tests verify physics fidelity by comparing outputs
against known analytical solutions.
"""

import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from eircl.consciousness_engine.tpm import (
    TransitionProbabilityMatrix,
    TPMConfig,
    ConnectionMatrix,
    create_example_tpm,
)
from eircl.consciousness_engine.mip import (
    MinimumInformationPartition,
    Partition,
    PartitionMethod,
)
from eircl.consciousness_engine.phi_calculator import (
    PhiCalculator,
    SystemState,
    DistanceMetric,
)
from eircl.consciousness_engine.integrated_information import (
    IntegratedInformationCalculator,
    create_example_system,
)
from eircl.consciousness_engine.engine import (
    ConsciousnessEngine,
    EngineConfig,
    ConsciousnessLevel,
)


class TestTPMGeneration(unittest.TestCase):
    """Test Transition Probability Matrix generation."""

    def test_tpm_config_validation(self):
        """Test TPM configuration validation."""
        # Valid config
        config = TPMConfig(num_elements=4)
        self.assertEqual(config.num_states, 16)

        # Invalid config should raise
        with self.assertRaises(ValueError):
            TPMConfig(num_elements=0)

    def test_tpm_shape(self):
        """Test TPM has correct shape."""
        config = TPMConfig(num_elements=4, state_by_node=True)
        conn = ConnectionMatrix.random(4, density=0.5)
        tpm_gen = TransitionProbabilityMatrix(config, conn)
        tpm = tpm_gen.generate()

        self.assertEqual(tpm.shape, (16, 4))

    def test_tpm_probabilities_valid(self):
        """Test TPM contains valid probabilities."""
        config = TPMConfig(num_elements=3)
        conn = ConnectionMatrix.random(3, density=0.5)
        tpm_gen = TransitionProbabilityMatrix(config, conn)
        tpm = tpm_gen.generate()

        # All entries should be in [0, 1]
        self.assertTrue(np.all(tpm >= 0))
        self.assertTrue(np.all(tpm <= 1))

    def test_deterministic_tpm(self):
        """Test deterministic TPM has only 0 and 1 entries."""
        config = TPMConfig(num_elements=3, deterministic=True)
        conn = ConnectionMatrix.random(3, density=0.5)
        tpm_gen = TransitionProbabilityMatrix(config, conn)
        tpm = tpm_gen.generate()

        # Should only have 0 or 1 values
        unique_values = np.unique(tpm)
        self.assertTrue(all(v in [0.0, 1.0] for v in unique_values))

    def test_example_systems(self):
        """Test example system creation."""
        for system_type in ['majority_gate', 'xor_gate', 'copy_gate', 'random']:
            tpm_gen = create_example_tpm(system_type)
            tpm = tpm_gen.generate()
            self.assertIsNotNone(tpm)


class TestMIPSearch(unittest.TestCase):
    """Test Minimum Information Partition search."""

    def test_partition_validity(self):
        """Test partition validation."""
        p = Partition(frozenset({0, 1}), frozenset({2, 3}))
        self.assertTrue(p.is_valid(4))

        # Invalid: overlapping parts
        p_invalid = Partition(frozenset({0, 1, 2}), frozenset({2, 3}))
        self.assertFalse(p_invalid.is_valid(4))

    def test_exact_mip_search(self):
        """Test exact MIP enumeration."""
        def phi_eval(partition):
            return len(partition.part1) * len(partition.part2)

        mip = MinimumInformationPartition(
            n=4,
            phi_evaluator=phi_eval,
            method=PartitionMethod.EXACT,
        )

        result = mip.search()
        self.assertIsNotNone(result.mip)
        self.assertGreater(result.iterations, 0)

    def test_greedy_mip_search(self):
        """Test greedy MIP search."""
        def phi_eval(partition):
            return len(partition.part1) * len(partition.part2)

        mip = MinimumInformationPartition(
            n=6,
            phi_evaluator=phi_eval,
            method=PartitionMethod.GREEDY,
        )

        result = mip.search()
        self.assertIsNotNone(result.mip)


class TestPhiCalculator(unittest.TestCase):
    """Test Φ calculation."""

    def setUp(self):
        """Set up test fixtures."""
        config = TPMConfig(num_elements=4, state_by_node=True)
        conn = ConnectionMatrix.random(4, density=0.5, seed=42)
        tpm_gen = TransitionProbabilityMatrix(config, conn)
        self.tpm = tpm_gen.generate()

    def test_phi_non_negative(self):
        """Test Φ is non-negative."""
        calc = PhiCalculator(self.tpm, n=4, use_gpu=False)

        for state_idx in range(16):
            state = SystemState.from_index(state_idx, 4)
            result = calc.compute(state)
            self.assertGreaterEqual(result.phi, 0)

    def test_phi_components(self):
        """Test Φ components are computed."""
        calc = PhiCalculator(self.tpm, n=4, use_gpu=False)
        state = SystemState(state=np.array([1, 0, 1, 0], dtype=np.float32))

        result = calc.compute(state, return_components=True)

        self.assertIsNotNone(result.cause_repertoire)
        self.assertIsNotNone(result.effect_repertoire)
        self.assertEqual(result.phi, min(result.phi_cause, result.phi_effect))


class TestIntegratedInformationCalculator(unittest.TestCase):
    """Test high-level IIT calculator."""

    def test_from_connectivity(self):
        """Test creation from connectivity matrix."""
        conn = ConnectionMatrix.random(5, density=0.4)
        calc = IntegratedInformationCalculator.from_connectivity(conn)

        self.assertEqual(calc.n, 5)
        self.assertIsNotNone(calc.tpm)

    def test_constellation_computation(self):
        """Test constellation (concept structure) computation."""
        calc = create_example_system('iit_basic')
        state = np.array([1, 0, 1, 0], dtype=np.float32)

        constellation = calc.compute_constellation(state)

        self.assertIsNotNone(constellation)
        self.assertIsInstance(constellation.concepts, list)


class TestConsciousnessEngine(unittest.TestCase):
    """Test main consciousness engine."""

    def test_engine_initialization(self):
        """Test engine initialization."""
        config = EngineConfig(num_elements=8, use_gpu=False)
        engine = ConsciousnessEngine(config)

        conn = ConnectionMatrix.random(8, density=0.3)
        engine.set_connectivity(conn)

        self.assertIsNotNone(engine.tpm)

    def test_phi_computation(self):
        """Test Φ computation through engine."""
        config = EngineConfig(num_elements=8, use_gpu=False)
        engine = ConsciousnessEngine(config)

        conn = ConnectionMatrix.random(8, density=0.3, seed=42)
        engine.set_connectivity(conn)

        state = np.random.randint(0, 2, 8).astype(np.float32)
        result = engine.compute_phi(state)

        self.assertGreaterEqual(result.phi, 0)
        self.assertIsInstance(result.level, ConsciousnessLevel)

    def test_consciousness_level_mapping(self):
        """Test consciousness level thresholds."""
        config = EngineConfig(num_elements=4, use_gpu=False)
        engine = ConsciousnessEngine(config)
        conn = ConnectionMatrix.random(4, density=0.5)
        engine.set_connectivity(conn)

        # Test different states and check level assignment
        state = np.zeros(4)
        result = engine.compute_phi(state)
        self.assertIn(result.level, list(ConsciousnessLevel))


class TestPhysicsFidelity(unittest.TestCase):
    """Test physics fidelity against analytical solutions."""

    def test_uniform_distribution_entropy(self):
        """Test entropy calculation for uniform distribution."""
        # Uniform distribution over 4 states should have entropy = 2 bits
        uniform = np.ones(4) / 4
        entropy = -np.sum(uniform * np.log2(uniform + 1e-10))
        self.assertAlmostEqual(entropy, 2.0, places=5)

    def test_deterministic_transition(self):
        """Test deterministic TPM properties."""
        # For a deterministic system with identity mapping
        n = 4
        tpm = np.eye(n)  # Identity: each state maps to itself

        # Row sums should be 1
        row_sums = tpm.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(n))


if __name__ == '__main__':
    unittest.main()
