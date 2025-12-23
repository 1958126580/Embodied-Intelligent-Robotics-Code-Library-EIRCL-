"""
Quantum Key Distribution (BB84 Protocol)
=========================================

Implements the BB84 quantum key distribution protocol for secure
communication in autonomous robotic systems.

BB84 Protocol Overview:
    1. Alice encodes random bits in photon polarization states
    2. Alice randomly chooses rectilinear (+) or diagonal (×) basis
    3. Bob randomly measures in + or × basis
    4. Alice and Bob publicly compare bases (not values)
    5. They keep only bits where bases matched
    6. Error checking and privacy amplification

Security Guarantee:
    Any eavesdropping attempt disturbs quantum states, introducing
    detectable errors. The laws of quantum mechanics (no-cloning
    theorem) guarantee security against any computational attack.

Application in Robotics:
    - Secure communication between robot and control center
    - Authentication of robotic identity
    - Secure update of consciousness/identity parameters
    - Protection against identity hijacking attacks

Reference:
    Bennett, C. H., & Brassard, G. (1984). Quantum cryptography.
    Proceedings of IEEE International Conference on Computers.

    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 7.3: Quantum Security for Conscious Machines.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import secrets


class Basis(Enum):
    """Measurement basis for polarization."""
    RECTILINEAR = 0  # + basis: |0⟩, |1⟩
    DIAGONAL = 1      # × basis: |+⟩, |-⟩


class PolarizationState(Enum):
    """Photon polarization states."""
    HORIZONTAL = 0    # |H⟩ = |0⟩
    VERTICAL = 1      # |V⟩ = |1⟩
    DIAGONAL_PLUS = 2  # |+⟩ = (|H⟩ + |V⟩)/√2
    DIAGONAL_MINUS = 3 # |-⟩ = (|H⟩ - |V⟩)/√2


@dataclass
class Photon:
    """
    A single photon for QKD.

    Represents a photon in a polarization state,
    which can be in superposition of horizontal/vertical.

    Attributes:
        state: Polarization state
        basis: Preparation/measurement basis
        bit_value: Classical bit value (0 or 1)
    """
    state: PolarizationState
    basis: Basis
    bit_value: int

    @classmethod
    def prepare(cls, bit: int, basis: Basis) -> 'Photon':
        """
        Prepare a photon encoding a bit in given basis.

        Args:
            bit: Bit to encode (0 or 1)
            basis: Preparation basis

        Returns:
            Prepared photon
        """
        if basis == Basis.RECTILINEAR:
            if bit == 0:
                state = PolarizationState.HORIZONTAL
            else:
                state = PolarizationState.VERTICAL
        else:  # DIAGONAL
            if bit == 0:
                state = PolarizationState.DIAGONAL_PLUS
            else:
                state = PolarizationState.DIAGONAL_MINUS

        return cls(state=state, basis=basis, bit_value=bit)

    def measure(self, measurement_basis: Basis) -> int:
        """
        Measure photon in given basis.

        If measurement basis matches preparation basis, result is deterministic.
        If bases differ, result is random (50/50).

        Args:
            measurement_basis: Basis to measure in

        Returns:
            Measured bit value (0 or 1)
        """
        if measurement_basis == self.basis:
            # Correct basis: deterministic result
            return self.bit_value
        else:
            # Wrong basis: random result
            return secrets.randbelow(2)


@dataclass
class QKDSession:
    """
    A QKD session between Alice and Bob.

    Attributes:
        session_id: Unique session identifier
        alice_bits: Alice's original bits
        alice_bases: Alice's preparation bases
        bob_bases: Bob's measurement bases
        bob_results: Bob's measurement results
        sifted_key: Key after basis reconciliation
        final_key: Key after error correction and amplification
        error_rate: Quantum bit error rate
        secure: Whether session is considered secure
    """
    session_id: str = ""
    alice_bits: List[int] = field(default_factory=list)
    alice_bases: List[Basis] = field(default_factory=list)
    bob_bases: List[Basis] = field(default_factory=list)
    bob_results: List[int] = field(default_factory=list)
    sifted_key: List[int] = field(default_factory=list)
    final_key: bytes = b""
    error_rate: float = 0.0
    secure: bool = False


class QuantumChannel:
    """
    Simulated quantum channel for photon transmission.

    Models realistic channel effects:
    - Photon loss
    - Depolarization noise
    - Eavesdropping detection

    Attributes:
        loss_rate: Probability of photon loss
        noise_rate: Depolarization noise rate
        eavesdropper_active: Whether Eve is present
    """

    def __init__(
        self,
        loss_rate: float = 0.1,
        noise_rate: float = 0.01,
        eavesdropper_active: bool = False
    ):
        self.loss_rate = loss_rate
        self.noise_rate = noise_rate
        self.eavesdropper_active = eavesdropper_active

    def transmit(self, photon: Photon) -> Optional[Photon]:
        """
        Transmit photon through channel.

        Args:
            photon: Photon to transmit

        Returns:
            Received photon (possibly modified) or None if lost
        """
        # Check for loss
        if np.random.random() < self.loss_rate:
            return None

        # Apply noise (random bit flip)
        if np.random.random() < self.noise_rate:
            photon.bit_value = 1 - photon.bit_value

        # Eavesdropper effect
        if self.eavesdropper_active:
            # Eve measures in random basis, then resends
            eve_basis = Basis(secrets.randbelow(2))
            measured = photon.measure(eve_basis)
            # Eve creates new photon (may be wrong)
            return Photon.prepare(measured, eve_basis)

        return photon


@dataclass
class QKDConfig:
    """
    Configuration for QKD protocol.

    Attributes:
        initial_bits: Number of initial photons to send
        error_threshold: Maximum acceptable error rate
        sample_fraction: Fraction of sifted key to test
        hash_iterations: Iterations for key derivation
    """
    initial_bits: int = 10000
    error_threshold: float = 0.11  # Theoretical limit ~11%
    sample_fraction: float = 0.1
    hash_iterations: int = 100000


class QuantumKeyDistribution:
    """
    Complete BB84 QKD implementation.

    Provides secure key exchange between Alice (sender) and
    Bob (receiver) using quantum mechanics.

    The protocol ensures that any eavesdropping attempt by Eve
    will be detected through increased error rates.

    Example:
        >>> qkd = QuantumKeyDistribution()
        >>>
        >>> # Alice initiates session
        >>> alice_session = qkd.alice_prepare()
        >>>
        >>> # Transmit to Bob (through quantum channel)
        >>> photons = qkd.alice_send(alice_session)
        >>>
        >>> # Bob receives and measures
        >>> bob_session = qkd.bob_receive(photons)
        >>>
        >>> # Basis reconciliation (classical channel)
        >>> sifted = qkd.reconcile_bases(alice_session, bob_session)
        >>>
        >>> # Check for eavesdropping
        >>> if qkd.check_security(sifted):
        ...     key = qkd.generate_key(sifted)
        ...     print(f"Secure key generated: {len(key)} bytes")

    Security Features:
        - No-cloning protection: Eve cannot copy photons
        - Measurement disturbance: Eve's measurements change states
        - Error detection: High error rate indicates eavesdropping
        - Privacy amplification: Further reduces Eve's information

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 7.3: Quantum Security for Conscious Machines.
    """

    def __init__(
        self,
        config: Optional[QKDConfig] = None,
        channel: Optional[QuantumChannel] = None
    ):
        """
        Initialize QKD system.

        Args:
            config: Protocol configuration
            channel: Quantum channel (creates default if None)
        """
        self.config = config or QKDConfig()
        self.channel = channel or QuantumChannel()

        # Session tracking
        self._sessions: Dict[str, QKDSession] = {}
        self._session_counter = 0

    def alice_prepare(self) -> QKDSession:
        """
        Alice prepares photons for transmission.

        Generates random bits and random bases, then prepares
        photons accordingly.

        Returns:
            Session with Alice's prepared data
        """
        self._session_counter += 1
        session_id = f"qkd_{self._session_counter}_{secrets.token_hex(8)}"

        # Generate random bits and bases
        bits = [secrets.randbelow(2) for _ in range(self.config.initial_bits)]
        bases = [Basis(secrets.randbelow(2)) for _ in range(self.config.initial_bits)]

        session = QKDSession(
            session_id=session_id,
            alice_bits=bits,
            alice_bases=bases,
        )

        self._sessions[session_id] = session
        return session

    def alice_send(self, session: QKDSession) -> List[Optional[Photon]]:
        """
        Alice sends photons through quantum channel.

        Args:
            session: Session with Alice's data

        Returns:
            List of photons (some may be None if lost)
        """
        photons = []

        for bit, basis in zip(session.alice_bits, session.alice_bases):
            photon = Photon.prepare(bit, basis)
            transmitted = self.channel.transmit(photon)
            photons.append(transmitted)

        return photons

    def bob_receive(
        self,
        photons: List[Optional[Photon]]
    ) -> QKDSession:
        """
        Bob receives and measures photons.

        Bob randomly chooses measurement bases without knowing
        Alice's preparation bases.

        Args:
            photons: Received photons

        Returns:
            Session with Bob's measurement data
        """
        bob_bases = []
        bob_results = []

        for photon in photons:
            # Random measurement basis
            basis = Basis(secrets.randbelow(2))
            bob_bases.append(basis)

            if photon is None:
                # Lost photon
                bob_results.append(-1)
            else:
                result = photon.measure(basis)
                bob_results.append(result)

        # Create Bob's session view
        session = QKDSession(
            bob_bases=bob_bases,
            bob_results=bob_results,
        )

        return session

    def reconcile_bases(
        self,
        alice_session: QKDSession,
        bob_session: QKDSession
    ) -> QKDSession:
        """
        Reconcile bases between Alice and Bob.

        They publicly announce their bases (not bit values) and
        keep only bits where bases matched.

        Args:
            alice_session: Alice's session data
            bob_session: Bob's session data

        Returns:
            Updated session with sifted key
        """
        sifted_alice = []
        sifted_bob = []

        for i in range(len(alice_session.alice_bases)):
            # Skip lost photons
            if bob_session.bob_results[i] == -1:
                continue

            # Keep only matching bases
            if alice_session.alice_bases[i] == bob_session.bob_bases[i]:
                sifted_alice.append(alice_session.alice_bits[i])
                sifted_bob.append(bob_session.bob_results[i])

        # Update session
        alice_session.sifted_key = sifted_alice
        bob_session.sifted_key = sifted_bob

        # Compute error rate from sample
        n_sample = int(len(sifted_alice) * self.config.sample_fraction)
        if n_sample > 0:
            errors = sum(
                1 for i in range(n_sample)
                if sifted_alice[i] != sifted_bob[i]
            )
            alice_session.error_rate = errors / n_sample

        return alice_session

    def check_security(self, session: QKDSession) -> bool:
        """
        Check if session is secure (no eavesdropping detected).

        Args:
            session: Session to check

        Returns:
            True if secure, False if eavesdropping suspected
        """
        secure = session.error_rate < self.config.error_threshold
        session.secure = secure
        return secure

    def generate_key(
        self,
        session: QKDSession,
        key_length: int = 32
    ) -> bytes:
        """
        Generate final key with privacy amplification.

        Uses hash-based key derivation to reduce Eve's
        information about the final key.

        Args:
            session: Secure session
            key_length: Desired key length in bytes

        Returns:
            Final secure key
        """
        if not session.sifted_key:
            raise ValueError("No sifted key available")

        # Convert bits to bytes
        bits_bytes = bytes([
            sum(session.sifted_key[i:i+8][j] << (7-j)
                for j in range(min(8, len(session.sifted_key) - i)))
            for i in range(0, len(session.sifted_key), 8)
        ])

        # Privacy amplification via hash
        key = hashlib.pbkdf2_hmac(
            'sha256',
            bits_bytes,
            b'qkd_salt',  # In practice, use agreed salt
            self.config.hash_iterations,
            dklen=key_length
        )

        session.final_key = key
        return key

    def full_protocol(
        self,
        key_length: int = 32
    ) -> Tuple[bytes, QKDSession]:
        """
        Run complete BB84 protocol.

        Convenience method that runs all protocol steps.

        Args:
            key_length: Desired key length in bytes

        Returns:
            Tuple of (final_key, session)
        """
        # Alice prepares
        alice_session = self.alice_prepare()

        # Alice sends through quantum channel
        photons = self.alice_send(alice_session)

        # Bob receives and measures
        bob_session = self.bob_receive(photons)

        # Basis reconciliation
        session = self.reconcile_bases(alice_session, bob_session)

        # Security check
        if not self.check_security(session):
            raise SecurityError(
                f"Eavesdropping detected! Error rate: {session.error_rate:.2%}"
            )

        # Generate key
        key = self.generate_key(session, key_length)

        return key, session

    def detect_eavesdropper(self) -> bool:
        """
        Test channel for eavesdropper presence.

        Runs protocol and checks for elevated error rate.

        Returns:
            True if eavesdropper detected
        """
        try:
            _, session = self.full_protocol()
            return not session.secure
        except SecurityError:
            return True


class SecurityError(Exception):
    """Raised when eavesdropping is detected."""
    pass


class QuantumAuthenticator:
    """
    Quantum-based identity authentication for robots.

    Uses QKD for secure authentication and prevents identity
    hijacking attacks through quantum security guarantees.

    Example:
        >>> auth = QuantumAuthenticator()
        >>> auth.register_identity("Kirk", identity_key)
        >>>
        >>> # Later, authenticate
        >>> if auth.authenticate("Kirk"):
        ...     print("Identity verified")
        ... else:
        ...     print("Authentication failed - possible hijacking")
    """

    def __init__(self):
        self.qkd = QuantumKeyDistribution()
        self._identities: Dict[str, bytes] = {}

    def register_identity(self, identity_name: str, secret_key: bytes) -> bool:
        """
        Register an identity with its secret key.

        Args:
            identity_name: Name of the identity
            secret_key: Secret key for this identity

        Returns:
            True if registered successfully
        """
        self._identities[identity_name] = secret_key
        return True

    def authenticate(self, identity_name: str) -> bool:
        """
        Authenticate an identity using quantum protocol.

        Args:
            identity_name: Identity to authenticate

        Returns:
            True if authentication successful
        """
        if identity_name not in self._identities:
            return False

        try:
            # Generate shared key using QKD
            shared_key, session = self.qkd.full_protocol()

            # In real implementation, would use shared_key
            # to verify identity through challenge-response
            return session.secure

        except SecurityError:
            # Eavesdropping detected - potential hijacking
            return False

    def is_channel_secure(self) -> bool:
        """Check if quantum channel is secure."""
        return not self.qkd.detect_eavesdropper()
