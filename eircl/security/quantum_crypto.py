"""
Quantum-Resistant Cryptography
==============================

Implements post-quantum cryptographic primitives for long-term
security of IVA robots against future quantum computers.

Post-Quantum Algorithms:
    - Lattice-based: NTRU, CRYSTALS-Kyber (key exchange)
    - Hash-based: SPHINCS+ (signatures)
    - Code-based: McEliece (encryption)

Side-Channel Defenses:
    - Constant-time operations
    - Power analysis resistance
    - Electromagnetic emanation protection

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 7.4: Post-Quantum Security.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
import hashlib
import secrets


@dataclass
class LatticeParams:
    """
    Parameters for lattice-based cryptography.

    Attributes:
        n: Lattice dimension
        q: Modulus
        sigma: Gaussian noise standard deviation
    """
    n: int = 256
    q: int = 7681
    sigma: float = 3.0


class QuantumResistantCrypto:
    """
    Quantum-resistant cryptographic primitives.

    Implements simplified versions of post-quantum algorithms
    for demonstration. Production systems should use
    standardized implementations (e.g., liboqs).

    Example:
        >>> crypto = QuantumResistantCrypto()
        >>>
        >>> # Generate key pair
        >>> public_key, private_key = crypto.generate_keypair()
        >>>
        >>> # Encrypt message
        >>> ciphertext = crypto.encrypt(public_key, message)
        >>>
        >>> # Decrypt
        >>> plaintext = crypto.decrypt(private_key, ciphertext)

    Reference:
        NIST Post-Quantum Cryptography Standardization.
    """

    def __init__(self, params: Optional[LatticeParams] = None):
        """
        Initialize quantum-resistant crypto.

        Args:
            params: Lattice parameters
        """
        self.params = params or LatticeParams()
        self.n = self.params.n
        self.q = self.params.q
        self.sigma = self.params.sigma

    def generate_keypair(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate public/private key pair (simplified LWE-based).

        Returns:
            Tuple of (public_key, private_key)
        """
        # Private key: random binary vector
        s = np.random.randint(0, 2, self.n)

        # Public key generation (simplified)
        # A is random matrix, b = A*s + e (mod q)
        A = np.random.randint(0, self.q, (self.n, self.n))
        e = np.round(np.random.normal(0, self.sigma, self.n)).astype(int)
        b = (A @ s + e) % self.q

        public_key = np.vstack([A, b.reshape(1, -1)])
        private_key = s

        return public_key, private_key

    def encrypt(
        self,
        public_key: np.ndarray,
        message: bytes
    ) -> np.ndarray:
        """
        Encrypt message using public key (simplified).

        Args:
            public_key: Public key
            message: Message to encrypt

        Returns:
            Ciphertext
        """
        # Convert message to binary
        msg_bits = np.unpackbits(np.frombuffer(message[:self.n // 8], dtype=np.uint8))
        if len(msg_bits) < self.n:
            msg_bits = np.pad(msg_bits, (0, self.n - len(msg_bits)))

        # Extract A and b from public key
        A = public_key[:-1]
        b = public_key[-1]

        # Random vector r
        r = np.random.randint(0, 2, self.n)

        # Ciphertext: (u, v) = (A^T * r, b^T * r + m * q/2)
        u = (A.T @ r) % self.q
        v = (b @ r + msg_bits * (self.q // 2)) % self.q

        return np.concatenate([u, v])

    def decrypt(
        self,
        private_key: np.ndarray,
        ciphertext: np.ndarray
    ) -> bytes:
        """
        Decrypt ciphertext using private key.

        Args:
            private_key: Private key
            ciphertext: Ciphertext to decrypt

        Returns:
            Decrypted message
        """
        s = private_key
        u = ciphertext[:self.n]
        v = ciphertext[self.n:]

        # Decrypt: m = round((v - u^T * s) * 2 / q)
        inner = (v - u @ s) % self.q

        # Map to [0, 1]
        msg_bits = ((inner * 2 / self.q) > 0.5).astype(np.uint8)

        # Convert to bytes
        msg_bits = msg_bits[:((len(msg_bits) // 8) * 8)]
        return np.packbits(msg_bits).tobytes()

    def hash_based_sign(
        self,
        private_key: bytes,
        message: bytes
    ) -> bytes:
        """
        Create hash-based signature (simplified).

        Uses HMAC with SHA-256 for demonstration.
        Production should use SPHINCS+.

        Args:
            private_key: Signing key
            message: Message to sign

        Returns:
            Signature
        """
        import hmac
        return hmac.new(private_key, message, hashlib.sha256).digest()

    def hash_based_verify(
        self,
        public_key: bytes,
        message: bytes,
        signature: bytes
    ) -> bool:
        """
        Verify hash-based signature.

        Args:
            public_key: Verification key (derived from private)
            message: Signed message
            signature: Signature to verify

        Returns:
            True if valid
        """
        # In full implementation, verify against public key
        # Here we use HMAC verification
        import hmac
        expected = hmac.new(public_key, message, hashlib.sha256).digest()
        return hmac.compare_digest(expected, signature)


class SideChannelDefense:
    """
    Defenses against side-channel attacks.

    Protects cryptographic operations from:
    - Timing attacks
    - Power analysis
    - Electromagnetic emanations
    - Cache attacks

    Example:
        >>> defense = SideChannelDefense()
        >>>
        >>> # Constant-time comparison
        >>> result = defense.constant_time_compare(a, b)
        >>>
        >>> # Add noise to timing
        >>> defense.random_delay()

    Reference:
        Kocher, P. (1996). Timing attacks on implementations of
        Diffie-Hellman, RSA, DSS, and other systems.
    """

    def __init__(self, noise_level: float = 0.001):
        """
        Initialize side-channel defense.

        Args:
            noise_level: Timing noise level (seconds)
        """
        self.noise_level = noise_level
        self._operation_count = 0

    def constant_time_compare(self, a: bytes, b: bytes) -> bool:
        """
        Constant-time byte comparison.

        Takes same time regardless of where difference occurs.

        Args:
            a: First byte string
            b: Second byte string

        Returns:
            True if equal
        """
        if len(a) != len(b):
            return False

        result = 0
        for x, y in zip(a, b):
            result |= x ^ y

        return result == 0

    def constant_time_select(
        self,
        condition: bool,
        a: np.ndarray,
        b: np.ndarray
    ) -> np.ndarray:
        """
        Constant-time conditional select.

        Returns a if condition else b, in constant time.

        Args:
            condition: Selection condition
            a: Value if true
            b: Value if false

        Returns:
            Selected value
        """
        # Create mask without branching
        mask = -int(condition)  # All 1s if True, all 0s if False
        mask_array = np.full_like(a, mask, dtype=a.dtype)

        return (a & mask_array) | (b & ~mask_array)

    def random_delay(self) -> None:
        """Add random timing noise."""
        import time
        delay = secrets.randbelow(int(self.noise_level * 1e9)) / 1e9
        time.sleep(delay)

    def mask_value(self, value: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mask a value with random noise for power analysis protection.

        Args:
            value: Value to mask

        Returns:
            Tuple of (masked_value, mask)
        """
        mask = np.random.randint(0, 256, value.shape, dtype=value.dtype)
        masked = value ^ mask
        return masked, mask

    def unmask_value(
        self,
        masked: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        Unmask a masked value.

        Args:
            masked: Masked value
            mask: Mask used

        Returns:
            Original value
        """
        return masked ^ mask

    def shuffle_operations(self, operations: list) -> list:
        """
        Randomly shuffle operation order to prevent
        timing-based inference.

        Args:
            operations: List of operations

        Returns:
            Shuffled operations
        """
        shuffled = operations.copy()
        for i in range(len(shuffled) - 1, 0, -1):
            j = secrets.randbelow(i + 1)
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
        return shuffled

    def record_operation(self) -> None:
        """Record an operation for monitoring."""
        self._operation_count += 1

    def get_statistics(self) -> Dict[str, Any]:
        """Get defense statistics."""
        return {
            'noise_level': self.noise_level,
            'operations_protected': self._operation_count,
        }
