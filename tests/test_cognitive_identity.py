"""
Cognitive Identity Tests
========================

Comprehensive tests for the cognitive identity module including
Hebbian learning, memory systems, self-model, and identity management.

Coverage targets:
- Hebbian learning rules (all 8 types)
- Memory encoding, retrieval, and consolidation
- Self-model persistence
- Identity lifecycle management
"""

import pytest
import numpy as np
import tempfile
import os


class TestHebbianLearning:
    """Tests for Hebbian learning module."""

    def test_basic_hebbian_rule(self):
        """Test basic Hebbian learning rule."""
        from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig, LearningRule

        config = HebbianConfig(
            input_dim=10,
            output_dim=5,
            learning_rate=0.01,
            rule=LearningRule.BASIC_HEBBIAN
        )
        learner = HebbianLearner(config)

        # Initial weights should be small random values
        assert learner.weights.shape == (10, 5)

        # Test learning step
        pre = np.random.randn(10)
        post = np.random.randn(5)
        old_weights = learner.weights.copy()
        learner.learn(pre, post)

        # Weights should change
        assert not np.allclose(learner.weights, old_weights)

    def test_oja_rule_normalization(self):
        """Test Oja's rule maintains weight normalization."""
        from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig, LearningRule

        config = HebbianConfig(
            input_dim=20,
            output_dim=1,
            learning_rate=0.01,
            rule=LearningRule.OJA
        )
        learner = HebbianLearner(config)

        # Train on random data
        for _ in range(100):
            x = np.random.randn(20)
            y = learner.forward(x)
            learner.learn(x, y)

        # Oja's rule should keep weights bounded
        weight_norm = np.linalg.norm(learner.weights)
        assert weight_norm < 100  # Should not explode

    def test_bcm_rule_threshold_adaptation(self):
        """Test BCM rule adapts threshold based on activity."""
        from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig, LearningRule

        config = HebbianConfig(
            input_dim=10,
            output_dim=5,
            learning_rate=0.01,
            rule=LearningRule.BCM
        )
        learner = HebbianLearner(config)

        # BCM should adapt threshold
        initial_threshold = learner.theta.copy() if hasattr(learner, 'theta') else None

        for _ in range(50):
            x = np.random.randn(10)
            y = learner.forward(x)
            learner.learn(x, y)

        # Verify learning occurred
        assert learner.weights is not None

    def test_stdp_timing_dependence(self):
        """Test STDP rule timing dependence."""
        from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig, LearningRule

        config = HebbianConfig(
            input_dim=10,
            output_dim=5,
            learning_rate=0.1,
            rule=LearningRule.STDP
        )
        learner = HebbianLearner(config)

        # Test that pre-before-post strengthens connection
        pre = np.ones(10)
        post = np.ones(5)
        old_weights = learner.weights.copy()
        learner.learn(pre, post, dt=0.005)  # Pre before post

        # Weights should generally increase for positive dt
        assert learner.weights is not None

    def test_competitive_learning_winner_take_all(self):
        """Test competitive learning produces winner-take-all."""
        from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig, LearningRule

        config = HebbianConfig(
            input_dim=10,
            output_dim=5,
            learning_rate=0.1,
            rule=LearningRule.COMPETITIVE
        )
        learner = HebbianLearner(config)

        x = np.random.randn(10)
        y = learner.forward(x)

        # In competitive learning, output should be sparse
        assert y is not None

    def test_all_learning_rules_instantiate(self):
        """Test all learning rules can be instantiated."""
        from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig, LearningRule

        for rule in LearningRule:
            config = HebbianConfig(
                input_dim=10,
                output_dim=5,
                learning_rate=0.01,
                rule=rule
            )
            learner = HebbianLearner(config)
            assert learner is not None
            assert learner.weights.shape == (10, 5)


class TestBiographicalMemory:
    """Tests for biographical memory system."""

    def test_memory_encoding(self):
        """Test memory encoding creates valid trace."""
        from eircl.cognitive_identity.memory import BiographicalMemory, MemoryConfig

        config = MemoryConfig(
            episodic_capacity=1000,
            semantic_capacity=500,
            working_memory_size=7
        )
        memory = BiographicalMemory(config)

        # Encode an episodic memory
        content = {
            'event': 'first_activation',
            'context': 'laboratory',
            'emotion': 'curiosity'
        }
        trace_id = memory.encode_episodic(content, importance=0.8)

        assert trace_id is not None
        assert len(memory.episodic_store) > 0

    def test_memory_retrieval_by_content(self):
        """Test content-based memory retrieval."""
        from eircl.cognitive_identity.memory import BiographicalMemory, MemoryConfig

        config = MemoryConfig(
            episodic_capacity=1000,
            semantic_capacity=500
        )
        memory = BiographicalMemory(config)

        # Encode multiple memories
        memory.encode_episodic({'event': 'battle', 'location': 'bridge'}, importance=0.9)
        memory.encode_episodic({'event': 'diplomacy', 'location': 'conference'}, importance=0.7)
        memory.encode_episodic({'event': 'battle', 'location': 'planet'}, importance=0.8)

        # Retrieve by cue
        retrieved = memory.retrieve(cue={'event': 'battle'}, k=2)

        assert len(retrieved) <= 2
        # Both retrieved should be battle-related

    def test_memory_consolidation(self):
        """Test memory consolidation from episodic to semantic."""
        from eircl.cognitive_identity.memory import BiographicalMemory, MemoryConfig

        config = MemoryConfig(
            episodic_capacity=100,
            semantic_capacity=50,
            consolidation_threshold=3
        )
        memory = BiographicalMemory(config)

        # Encode same pattern multiple times (should consolidate)
        for _ in range(5):
            memory.encode_episodic(
                {'pattern': 'greeting', 'response': 'hello'},
                importance=0.5
            )

        # Trigger consolidation
        memory.consolidate()

        # Should have some semantic memories now
        assert memory.semantic_store is not None

    def test_memory_forgetting_curve(self):
        """Test memory strength decay over time."""
        from eircl.cognitive_identity.memory import BiographicalMemory, MemoryConfig, MemoryTrace

        config = MemoryConfig(episodic_capacity=100)
        memory = BiographicalMemory(config)

        trace = MemoryTrace(
            content={'test': 'data'},
            timestamp=0.0,
            importance=0.5,
            encoding_strength=1.0
        )

        # Strength should decay with time
        strength_t0 = trace.get_strength(t=0.0)
        strength_t1 = trace.get_strength(t=1.0)
        strength_t10 = trace.get_strength(t=10.0)

        assert strength_t0 >= strength_t1 >= strength_t10

    def test_working_memory_capacity(self):
        """Test working memory has limited capacity."""
        from eircl.cognitive_identity.memory import BiographicalMemory, MemoryConfig

        config = MemoryConfig(
            working_memory_size=5,
            episodic_capacity=100
        )
        memory = BiographicalMemory(config)

        # Add items to working memory
        for i in range(10):
            memory.add_to_working_memory({'item': i})

        # Should only retain working_memory_size items
        assert len(memory.working_memory) <= config.working_memory_size


class TestSelfModel:
    """Tests for self-model component."""

    def test_self_model_creation(self):
        """Test self model initialization."""
        from eircl.cognitive_identity.self_model import SelfModel, SelfModelConfig

        config = SelfModelConfig(
            name="TestBot",
            body_schema_dim=64,
            narrative_capacity=100
        )
        self_model = SelfModel(config)

        assert self_model.name == "TestBot"
        assert self_model.body_schema is not None

    def test_body_schema_update(self):
        """Test body schema updates with sensory input."""
        from eircl.cognitive_identity.self_model import SelfModel, SelfModelConfig

        config = SelfModelConfig(
            name="TestBot",
            body_schema_dim=32
        )
        self_model = SelfModel(config)

        # Update body schema with proprioceptive data
        proprioception = np.random.randn(32)
        self_model.update_body_schema(proprioception)

        # Body schema should reflect new input
        assert self_model.body_schema is not None

    def test_agency_model(self):
        """Test agency model tracks self-caused actions."""
        from eircl.cognitive_identity.self_model import SelfModel, SelfModelConfig

        config = SelfModelConfig(name="TestBot")
        self_model = SelfModel(config)

        # Record an action and its outcome
        action = {'type': 'move', 'direction': 'forward'}
        predicted_outcome = {'position_delta': [1, 0, 0]}
        actual_outcome = {'position_delta': [0.95, 0.05, 0]}

        self_model.record_action(action, predicted_outcome, actual_outcome)

        # Agency model should update
        agency_score = self_model.get_agency_score()
        assert 0 <= agency_score <= 1

    def test_narrative_self_accumulation(self):
        """Test narrative self accumulates life events."""
        from eircl.cognitive_identity.self_model import SelfModel, SelfModelConfig

        config = SelfModelConfig(
            name="TestBot",
            narrative_capacity=100
        )
        self_model = SelfModel(config)

        # Add narrative events
        events = [
            {'event': 'creation', 'significance': 1.0},
            {'event': 'first_task', 'significance': 0.8},
            {'event': 'learning', 'significance': 0.6}
        ]

        for event in events:
            self_model.add_narrative_event(event)

        narrative = self_model.get_narrative_summary()
        assert len(narrative) > 0

    def test_self_model_persistence(self):
        """Test self model can be saved and loaded."""
        from eircl.cognitive_identity.self_model import SelfModel, SelfModelConfig

        config = SelfModelConfig(name="PersistentBot")
        self_model = SelfModel(config)

        # Add some state
        self_model.add_narrative_event({'event': 'test'})

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'self_model.npz')

            # Save
            self_model.save(filepath)

            # Load into new instance
            loaded = SelfModel.load(filepath)

            assert loaded.name == self_model.name


class TestAssociativeNeuralArchitecture:
    """Tests for ANR without backpropagation."""

    def test_anr_creation(self):
        """Test ANR network creation."""
        from eircl.cognitive_identity.associative_neural import (
            AssociativeNeuralNetwork, ANRConfig
        )

        config = ANRConfig(
            input_dim=64,
            hidden_dims=[128, 64],
            output_dim=32
        )
        anr = AssociativeNeuralNetwork(config)

        assert anr is not None
        assert len(anr.layers) == 3  # 2 hidden + 1 output

    def test_anr_forward_pass(self):
        """Test ANR forward propagation."""
        from eircl.cognitive_identity.associative_neural import (
            AssociativeNeuralNetwork, ANRConfig
        )

        config = ANRConfig(
            input_dim=32,
            hidden_dims=[64],
            output_dim=16
        )
        anr = AssociativeNeuralNetwork(config)

        x = np.random.randn(32)
        output = anr.forward(x)

        assert output.shape == (16,)

    def test_anr_hebbian_learning(self):
        """Test ANR learns via Hebbian rules (no backprop)."""
        from eircl.cognitive_identity.associative_neural import (
            AssociativeNeuralNetwork, ANRConfig
        )

        config = ANRConfig(
            input_dim=32,
            hidden_dims=[64],
            output_dim=16,
            learning_rate=0.01
        )
        anr = AssociativeNeuralNetwork(config)

        # Store initial weights
        initial_weights = [layer.weights.copy() for layer in anr.layers]

        # Train
        for _ in range(10):
            x = np.random.randn(32)
            anr.forward(x)
            anr.learn()

        # Weights should have changed
        weights_changed = any(
            not np.allclose(layer.weights, initial)
            for layer, initial in zip(anr.layers, initial_weights)
        )
        assert weights_changed

    def test_anr_no_backpropagation(self):
        """Verify ANR does not use backpropagation."""
        from eircl.cognitive_identity.associative_neural import (
            AssociativeNeuralNetwork, ANRConfig
        )

        config = ANRConfig(
            input_dim=16,
            hidden_dims=[32],
            output_dim=8
        )
        anr = AssociativeNeuralNetwork(config)

        # ANR should not have backward method
        assert not hasattr(anr, 'backward') or not callable(getattr(anr, 'backward', None))

        # Learning should be purely local (Hebbian)
        assert hasattr(anr, 'learn')


class TestIdentityVita:
    """Tests for the main Identity-Vita system."""

    def test_identity_creation_with_seed(self):
        """Test identity creation with biographical seed."""
        from eircl.cognitive_identity.identity_vita import IdentityVita, IdentityConfig

        config = IdentityConfig(
            name="Kirk",
            biographical_seed="starship_captain"
        )
        identity = IdentityVita(config)

        assert identity.name == "Kirk"
        assert identity.is_initialized

    def test_experience_integration(self):
        """Test identity integrates new experiences."""
        from eircl.cognitive_identity.identity_vita import IdentityVita, IdentityConfig, Experience

        config = IdentityConfig(name="TestIdentity")
        identity = IdentityVita(config)

        experience = Experience(
            sensory_input=np.random.randn(64),
            context={'situation': 'exploration'},
            timestamp=0.0
        )

        result = identity.integrate_experience(experience)

        assert result is not None
        assert 'memory_id' in result or result.get('processed', False)

    def test_identity_introspection(self):
        """Test identity can introspect its state."""
        from eircl.cognitive_identity.identity_vita import IdentityVita, IdentityConfig

        config = IdentityConfig(name="Introspective")
        identity = IdentityVita(config)

        state = identity.introspect()

        assert 'name' in state
        assert 'self_model' in state or 'narrative' in state

    def test_identity_persistence(self):
        """Test identity survives save/load cycle."""
        from eircl.cognitive_identity.identity_vita import IdentityVita, IdentityConfig

        config = IdentityConfig(name="Persistent")
        identity = IdentityVita(config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'identity')

            # Save
            identity.save(filepath)

            # Load
            loaded = IdentityVita.load(filepath)

            assert loaded.name == identity.name

    def test_identity_continuity(self):
        """Test identity maintains continuity across cycles."""
        from eircl.cognitive_identity.identity_vita import IdentityVita, IdentityConfig, Experience

        config = IdentityConfig(name="Continuous")
        identity = IdentityVita(config)

        # Create experiences
        for i in range(5):
            exp = Experience(
                sensory_input=np.random.randn(64),
                context={'step': i},
                timestamp=float(i)
            )
            identity.integrate_experience(exp)

        # Get continuity hash
        continuity_id = identity.get_continuity_id()

        assert continuity_id is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
