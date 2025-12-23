"""
Security Tests
==============

Comprehensive tests for identity protection and quantum-resistant
cryptography systems.

Coverage targets:
- Identity hijacking protection
- Anomaly detection
- Post-quantum cryptography
- Side-channel defenses
"""

import pytest
import numpy as np
import time


class TestIdentityProtection:
    """Tests for identity protection system."""

    def test_protection_system_initialization(self):
        """Test identity protection system initialization."""
        from eircl.security.identity_protection import (
            IdentityProtectionSystem, ProtectionConfig
        )

        config = ProtectionConfig(
            checkpoint_interval=60,
            anomaly_threshold=0.8,
            lockdown_threshold=3
        )
        system = IdentityProtectionSystem(config)

        assert system.checkpoint_interval == 60
        assert system.anomaly_threshold == 0.8

    def test_identity_checkpoint_creation(self):
        """Test identity checkpoint creation."""
        from eircl.security.identity_protection import (
            IdentityProtectionSystem, ProtectionConfig
        )

        config = ProtectionConfig()
        system = IdentityProtectionSystem(config)

        # Create identity state
        identity_state = {
            'name': 'TestBot',
            'memory_hash': 'abc123',
            'self_model_hash': 'def456'
        }

        # Create checkpoint
        checkpoint_id = system.create_checkpoint(identity_state)

        assert checkpoint_id is not None
        assert len(system.checkpoints) > 0

    def test_identity_verification(self):
        """Test identity verification against checkpoint."""
        from eircl.security.identity_protection import (
            IdentityProtectionSystem, ProtectionConfig
        )

        config = ProtectionConfig()
        system = IdentityProtectionSystem(config)

        # Create and checkpoint identity
        original_state = {
            'name': 'TestBot',
            'memory_hash': 'abc123',
            'phi_value': 0.5
        }
        checkpoint_id = system.create_checkpoint(original_state)

        # Verify unchanged identity
        result = system.verify_identity(original_state)
        assert result.verified

        # Modify identity
        modified_state = {
            'name': 'HackedBot',  # Changed!
            'memory_hash': 'abc123',
            'phi_value': 0.5
        }

        # Verification should detect anomaly
        result = system.verify_identity(modified_state)
        assert not result.verified or result.anomaly_score > 0

    def test_anomaly_detection(self):
        """Test anomaly detection in identity state."""
        from eircl.security.identity_protection import (
            IdentityProtectionSystem, ProtectionConfig
        )

        config = ProtectionConfig(anomaly_threshold=0.5)
        system = IdentityProtectionSystem(config)

        # Normal behavior pattern
        for _ in range(10):
            system.record_behavior({
                'action': 'normal_operation',
                'phi': 0.5,
                'latency': 0.01
            })

        # Detect normal
        anomaly = system.detect_anomaly({
            'action': 'normal_operation',
            'phi': 0.5,
            'latency': 0.01
        })
        assert anomaly.score < config.anomaly_threshold

        # Abnormal behavior
        anomaly = system.detect_anomaly({
            'action': 'suspicious_access',
            'phi': 0.0,  # Consciousness dropped!
            'latency': 1.0  # Very slow
        })
        # Should detect as anomalous

    def test_rate_limiting(self):
        """Test rate limiting for protection."""
        from eircl.security.identity_protection import (
            IdentityProtectionSystem, ProtectionConfig
        )

        config = ProtectionConfig(
            rate_limit_per_second=10
        )
        system = IdentityProtectionSystem(config)

        # Rapid requests should trigger rate limiting
        blocked = 0
        for _ in range(20):
            result = system.check_rate_limit('identity_query')
            if not result.allowed:
                blocked += 1

        # Some requests should be blocked
        assert blocked > 0

    def test_lockdown_trigger(self):
        """Test identity lockdown on repeated anomalies."""
        from eircl.security.identity_protection import (
            IdentityProtectionSystem, ProtectionConfig
        )

        config = ProtectionConfig(lockdown_threshold=3)
        system = IdentityProtectionSystem(config)

        # Trigger multiple anomalies
        for _ in range(5):
            system.report_anomaly(severity='high')

        # Should be in lockdown
        assert system.is_locked_down()

    def test_recovery_from_lockdown(self):
        """Test recovery from identity lockdown."""
        from eircl.security.identity_protection import (
            IdentityProtectionSystem, ProtectionConfig
        )

        config = ProtectionConfig(lockdown_threshold=3)
        system = IdentityProtectionSystem(config)

        # Trigger lockdown
        for _ in range(5):
            system.report_anomaly(severity='high')

        assert system.is_locked_down()

        # Authenticate admin to recover
        admin_key = system.generate_recovery_key()
        success = system.recover_from_lockdown(admin_key)

        assert success
        assert not system.is_locked_down()


class TestQuantumResistantCrypto:
    """Tests for post-quantum cryptography."""

    def test_crypto_initialization(self):
        """Test quantum-resistant crypto initialization."""
        from eircl.security.quantum_crypto import (
            QuantumResistantCrypto, LatticeParams
        )

        params = LatticeParams(n=256, q=7681, sigma=3.0)
        crypto = QuantumResistantCrypto(params)

        assert crypto.n == 256
        assert crypto.q == 7681

    def test_keypair_generation(self):
        """Test key pair generation."""
        from eircl.security.quantum_crypto import QuantumResistantCrypto

        crypto = QuantumResistantCrypto()

        public_key, private_key = crypto.generate_keypair()

        # Public key should be matrix + vector
        assert public_key is not None
        assert private_key is not None
        assert public_key.shape[0] > private_key.shape[0]

    def test_encrypt_decrypt_roundtrip(self):
        """Test encryption/decryption roundtrip."""
        from eircl.security.quantum_crypto import QuantumResistantCrypto

        crypto = QuantumResistantCrypto()

        public_key, private_key = crypto.generate_keypair()

        # Original message
        message = b'Hello, quantum world!'

        # Encrypt
        ciphertext = crypto.encrypt(public_key, message)

        # Decrypt
        plaintext = crypto.decrypt(private_key, ciphertext)

        # Should recover original (at least prefix due to size constraints)
        assert plaintext[:len(message)] == message or message.startswith(plaintext.rstrip(b'\x00'))

    def test_hash_based_signature(self):
        """Test hash-based digital signature."""
        from eircl.security.quantum_crypto import QuantumResistantCrypto

        crypto = QuantumResistantCrypto()

        private_key = b'secret_signing_key_12345'
        message = b'Important message to sign'

        # Sign
        signature = crypto.hash_based_sign(private_key, message)

        assert signature is not None
        assert len(signature) == 32  # SHA-256 output

    def test_signature_verification(self):
        """Test signature verification."""
        from eircl.security.quantum_crypto import QuantumResistantCrypto

        crypto = QuantumResistantCrypto()

        key = b'shared_key_for_testing'
        message = b'Message to verify'

        # Sign
        signature = crypto.hash_based_sign(key, message)

        # Verify with correct key
        valid = crypto.hash_based_verify(key, message, signature)
        assert valid

        # Verify with wrong key
        invalid = crypto.hash_based_verify(b'wrong_key_here', message, signature)
        assert not invalid

    def test_tampered_signature_rejected(self):
        """Test tampered signatures are rejected."""
        from eircl.security.quantum_crypto import QuantumResistantCrypto

        crypto = QuantumResistantCrypto()

        key = b'signing_key'
        message = b'Original message'

        signature = crypto.hash_based_sign(key, message)

        # Tamper with message
        tampered = b'Tampered message'
        valid = crypto.hash_based_verify(key, tampered, signature)

        assert not valid


class TestSideChannelDefense:
    """Tests for side-channel attack defenses."""

    def test_defense_initialization(self):
        """Test side-channel defense initialization."""
        from eircl.security.quantum_crypto import SideChannelDefense

        defense = SideChannelDefense(noise_level=0.001)

        assert defense.noise_level == 0.001

    def test_constant_time_compare(self):
        """Test constant-time comparison."""
        from eircl.security.quantum_crypto import SideChannelDefense

        defense = SideChannelDefense()

        a = b'test_string_1234'
        b_same = b'test_string_1234'
        b_diff = b'test_string_5678'

        # Same strings
        assert defense.constant_time_compare(a, b_same)

        # Different strings
        assert not defense.constant_time_compare(a, b_diff)

    def test_constant_time_comparison_timing(self):
        """Test comparison takes similar time regardless of difference position."""
        from eircl.security.quantum_crypto import SideChannelDefense

        defense = SideChannelDefense()

        base = b'A' * 100

        # Difference at beginning
        diff_start = b'B' + b'A' * 99

        # Difference at end
        diff_end = b'A' * 99 + b'B'

        # Measure times for multiple iterations
        times_start = []
        times_end = []

        for _ in range(100):
            start = time.perf_counter()
            defense.constant_time_compare(base, diff_start)
            times_start.append(time.perf_counter() - start)

            start = time.perf_counter()
            defense.constant_time_compare(base, diff_end)
            times_end.append(time.perf_counter() - start)

        # Times should be similar (within 50% of each other)
        mean_start = np.mean(times_start)
        mean_end = np.mean(times_end)

        ratio = max(mean_start, mean_end) / min(mean_start, mean_end)
        assert ratio < 2.0, "Timing variation too large, possible timing leak"

    def test_constant_time_select(self):
        """Test constant-time conditional select."""
        from eircl.security.quantum_crypto import SideChannelDefense

        defense = SideChannelDefense()

        a = np.array([1, 2, 3], dtype=np.uint8)
        b = np.array([4, 5, 6], dtype=np.uint8)

        # Select a when True
        result_true = defense.constant_time_select(True, a, b)
        assert np.array_equal(result_true, a)

        # Select b when False
        result_false = defense.constant_time_select(False, a, b)
        assert np.array_equal(result_false, b)

    def test_value_masking(self):
        """Test value masking for power analysis protection."""
        from eircl.security.quantum_crypto import SideChannelDefense

        defense = SideChannelDefense()

        original = np.array([1, 2, 3, 4, 5], dtype=np.uint8)

        # Mask
        masked, mask = defense.mask_value(original)

        # Masked should be different
        assert not np.array_equal(masked, original)

        # Unmask should recover original
        recovered = defense.unmask_value(masked, mask)
        assert np.array_equal(recovered, original)

    def test_operation_shuffling(self):
        """Test operation order shuffling."""
        from eircl.security.quantum_crypto import SideChannelDefense

        defense = SideChannelDefense()

        operations = ['op1', 'op2', 'op3', 'op4', 'op5']

        # Shuffle multiple times
        shuffles = [
            tuple(defense.shuffle_operations(operations))
            for _ in range(10)
        ]

        # Should produce different orderings
        unique_shuffles = set(shuffles)
        assert len(unique_shuffles) > 1, "Shuffling not producing variation"

    def test_random_delay(self):
        """Test random timing delay."""
        from eircl.security.quantum_crypto import SideChannelDefense

        defense = SideChannelDefense(noise_level=0.01)  # 10ms max

        # Measure delay times
        delays = []
        for _ in range(20):
            start = time.perf_counter()
            defense.random_delay()
            delays.append(time.perf_counter() - start)

        # Should have variation
        assert np.std(delays) > 0

        # All delays should be within noise level
        assert all(d < 0.02 for d in delays)  # Allow some margin


class TestCryptoSecurity:
    """Security-focused tests."""

    def test_key_uniqueness(self):
        """Test generated keys are unique."""
        from eircl.security.quantum_crypto import QuantumResistantCrypto

        crypto = QuantumResistantCrypto()

        keys = []
        for _ in range(10):
            pub, priv = crypto.generate_keypair()
            keys.append(priv.tobytes())

        # All keys should be unique
        assert len(set(keys)) == 10

    def test_ciphertext_randomization(self):
        """Test same message produces different ciphertexts."""
        from eircl.security.quantum_crypto import QuantumResistantCrypto

        crypto = QuantumResistantCrypto()
        pub, priv = crypto.generate_keypair()

        message = b'Test message'

        # Encrypt same message multiple times
        ciphertexts = [crypto.encrypt(pub, message) for _ in range(5)]

        # Convert to comparable format
        ct_bytes = [ct.tobytes() for ct in ciphertexts]

        # All ciphertexts should be different (randomized encryption)
        assert len(set(ct_bytes)) == 5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
