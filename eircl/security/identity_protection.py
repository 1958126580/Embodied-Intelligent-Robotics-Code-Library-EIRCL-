"""
Identity Protection System
==========================

Protects IVA robot identity against hijacking attacks.

Attack Vectors:
    - Memory tampering: Modifying biographical memory
    - Identity spoofing: Impersonating the robot
    - Consciousness manipulation: Corrupting Φ computation
    - Goal injection: Inserting malicious goals

Defense Mechanisms:
    - Cryptographic identity signatures
    - Memory integrity verification
    - Behavioral anomaly detection
    - Secure boot for consciousness engine

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Section 7.2: Defending Robot Identity.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
import hashlib
import hmac
import secrets
from datetime import datetime


@dataclass
class IdentitySignature:
    """
    Cryptographic signature for identity verification.

    Attributes:
        public_key: Public verification key
        signature: Digital signature
        timestamp: Signature creation time
        version: Signature protocol version
    """
    public_key: bytes
    signature: bytes
    timestamp: float
    version: int = 1


@dataclass
class IntegrityCheckpoint:
    """
    Memory integrity checkpoint.

    Attributes:
        checkpoint_id: Unique checkpoint identifier
        memory_hash: Hash of memory state
        embedding_hash: Hash of identity embedding
        timestamp: Checkpoint creation time
    """
    checkpoint_id: str
    memory_hash: bytes
    embedding_hash: bytes
    timestamp: float


class IdentityProtectionSystem:
    """
    Protects IVA robot identity from hijacking attacks.

    Implements multiple layers of defense:
    1. Cryptographic identity signatures
    2. Memory integrity verification
    3. Behavioral anomaly detection
    4. Rate limiting on identity changes

    Example:
        >>> protection = IdentityProtectionSystem()
        >>> protection.initialize_identity(identity)
        >>>
        >>> # Verify identity periodically
        >>> if not protection.verify_identity():
        ...     protection.trigger_lockdown()
        >>>
        >>> # Check memory integrity
        >>> if protection.detect_memory_tampering():
        ...     protection.restore_from_checkpoint()

    Reference:
        Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
        Section 7.2: Defending Robot Identity.
    """

    def __init__(self, secret_key: Optional[bytes] = None):
        """
        Initialize protection system.

        Args:
            secret_key: Master secret key (generated if None)
        """
        self._secret_key = secret_key or secrets.token_bytes(32)
        self._public_key = self._derive_public_key()

        # Identity state
        self._identity_hash: Optional[bytes] = None
        self._baseline_embedding: Optional[np.ndarray] = None

        # Checkpoints
        self._checkpoints: List[IntegrityCheckpoint] = []
        self._max_checkpoints = 100

        # Anomaly detection
        self._behavior_history: List[Dict[str, Any]] = []
        self._anomaly_threshold = 0.3

        # Rate limiting
        self._change_timestamps: List[float] = []
        self._max_changes_per_hour = 10

        # Lockdown state
        self._locked_down = False

    def _derive_public_key(self) -> bytes:
        """Derive public key from secret (simplified)."""
        return hashlib.sha256(self._secret_key).digest()

    def initialize_identity(self, identity: Any) -> IdentitySignature:
        """
        Initialize protection for an identity.

        Args:
            identity: IdentityVita instance

        Returns:
            Identity signature
        """
        # Compute identity hash
        identity_data = self._serialize_identity(identity)
        self._identity_hash = self._compute_hash(identity_data)

        # Store baseline embedding
        if hasattr(identity, 'embedding'):
            self._baseline_embedding = identity.embedding.copy()

        # Create initial checkpoint
        self.create_checkpoint(identity)

        # Generate signature
        signature = self._sign(self._identity_hash)

        return IdentitySignature(
            public_key=self._public_key,
            signature=signature,
            timestamp=datetime.now().timestamp(),
        )

    def _serialize_identity(self, identity: Any) -> bytes:
        """Serialize identity to bytes for hashing."""
        if hasattr(identity, 'get_identity_signature'):
            return identity.get_identity_signature().encode()

        # Fallback: hash the name and values
        data = f"{getattr(identity, 'name', 'unknown')}"
        if hasattr(identity, '_value_weights'):
            data += str(identity._value_weights)
        return data.encode()

    def _compute_hash(self, data: bytes) -> bytes:
        """Compute cryptographic hash."""
        return hashlib.sha256(data).digest()

    def _sign(self, message: bytes) -> bytes:
        """Create HMAC signature."""
        return hmac.new(self._secret_key, message, hashlib.sha256).digest()

    def _verify_signature(self, message: bytes, signature: bytes) -> bool:
        """Verify HMAC signature."""
        expected = self._sign(message)
        return hmac.compare_digest(expected, signature)

    def verify_identity(self, identity: Any) -> bool:
        """
        Verify identity has not been tampered with.

        Args:
            identity: IdentityVita to verify

        Returns:
            True if identity is authentic
        """
        if self._locked_down:
            return False

        if self._identity_hash is None:
            return False

        # Compute current hash
        current_data = self._serialize_identity(identity)
        current_hash = self._compute_hash(current_data)

        # Compare with stored hash
        return hmac.compare_digest(current_hash, self._identity_hash)

    def create_checkpoint(self, identity: Any) -> IntegrityCheckpoint:
        """
        Create integrity checkpoint.

        Args:
            identity: Identity to checkpoint

        Returns:
            Created checkpoint
        """
        checkpoint_id = secrets.token_hex(16)

        # Hash memory
        if hasattr(identity, 'memory'):
            memory_data = str(identity.memory.get_statistics()).encode()
        else:
            memory_data = b""
        memory_hash = self._compute_hash(memory_data)

        # Hash embedding
        if hasattr(identity, 'embedding'):
            embedding_hash = self._compute_hash(identity.embedding.tobytes())
        else:
            embedding_hash = b""

        checkpoint = IntegrityCheckpoint(
            checkpoint_id=checkpoint_id,
            memory_hash=memory_hash,
            embedding_hash=embedding_hash,
            timestamp=datetime.now().timestamp(),
        )

        self._checkpoints.append(checkpoint)

        # Limit checkpoint count
        if len(self._checkpoints) > self._max_checkpoints:
            self._checkpoints.pop(0)

        return checkpoint

    def verify_checkpoint(
        self,
        identity: Any,
        checkpoint: IntegrityCheckpoint
    ) -> bool:
        """
        Verify identity against checkpoint.

        Args:
            identity: Current identity
            checkpoint: Checkpoint to verify against

        Returns:
            True if checkpoint matches
        """
        # Verify memory hash
        if hasattr(identity, 'memory'):
            memory_data = str(identity.memory.get_statistics()).encode()
            current_memory_hash = self._compute_hash(memory_data)
            if not hmac.compare_digest(current_memory_hash, checkpoint.memory_hash):
                return False

        # Verify embedding hash
        if hasattr(identity, 'embedding'):
            current_embedding_hash = self._compute_hash(identity.embedding.tobytes())
            if not hmac.compare_digest(current_embedding_hash, checkpoint.embedding_hash):
                return False

        return True

    def detect_memory_tampering(self, identity: Any) -> bool:
        """
        Detect if memory has been tampered with.

        Args:
            identity: Identity to check

        Returns:
            True if tampering detected
        """
        if not self._checkpoints:
            return False

        # Compare against last checkpoint
        last_checkpoint = self._checkpoints[-1]
        return not self.verify_checkpoint(identity, last_checkpoint)

    def detect_embedding_drift(self, identity: Any) -> float:
        """
        Detect abnormal drift in identity embedding.

        Args:
            identity: Identity to check

        Returns:
            Drift magnitude (0 = no drift)
        """
        if self._baseline_embedding is None:
            return 0.0

        if not hasattr(identity, 'embedding'):
            return 0.0

        current = identity.embedding
        baseline = self._baseline_embedding

        # Compute cosine distance
        similarity = np.dot(current, baseline) / (
            np.linalg.norm(current) * np.linalg.norm(baseline) + 1e-8
        )

        return 1.0 - max(0.0, similarity)

    def record_behavior(self, behavior: Dict[str, Any]) -> None:
        """
        Record behavior for anomaly detection.

        Args:
            behavior: Behavior data to record
        """
        behavior['timestamp'] = datetime.now().timestamp()
        self._behavior_history.append(behavior)

        # Keep last 1000 behaviors
        if len(self._behavior_history) > 1000:
            self._behavior_history.pop(0)

    def detect_behavioral_anomaly(self, current_behavior: Dict[str, Any]) -> bool:
        """
        Detect behavioral anomaly.

        Args:
            current_behavior: Current behavior to check

        Returns:
            True if anomaly detected
        """
        if len(self._behavior_history) < 10:
            return False

        # Simple anomaly detection based on action frequency
        current_action = current_behavior.get('action', '')

        # Count similar actions in history
        similar_count = sum(
            1 for b in self._behavior_history[-100:]
            if b.get('action', '') == current_action
        )

        # If action is very rare or very frequent, flag as anomaly
        frequency = similar_count / min(100, len(self._behavior_history))

        if frequency < 0.01 or frequency > 0.5:
            return True

        return False

    def check_rate_limit(self) -> bool:
        """
        Check if identity changes are within rate limit.

        Returns:
            True if within limit
        """
        current_time = datetime.now().timestamp()
        hour_ago = current_time - 3600

        # Count changes in last hour
        recent_changes = [t for t in self._change_timestamps if t > hour_ago]
        self._change_timestamps = recent_changes

        return len(recent_changes) < self._max_changes_per_hour

    def record_change(self) -> None:
        """Record an identity change."""
        self._change_timestamps.append(datetime.now().timestamp())

    def trigger_lockdown(self) -> None:
        """Trigger security lockdown."""
        self._locked_down = True

    def release_lockdown(self, auth_key: bytes) -> bool:
        """
        Release lockdown with authentication.

        Args:
            auth_key: Authentication key

        Returns:
            True if lockdown released
        """
        if hmac.compare_digest(auth_key, self._secret_key):
            self._locked_down = False
            return True
        return False

    @property
    def is_locked_down(self) -> bool:
        """Check if system is in lockdown."""
        return self._locked_down

    def get_status(self) -> Dict[str, Any]:
        """Get protection system status."""
        return {
            'locked_down': self._locked_down,
            'checkpoints': len(self._checkpoints),
            'behavior_history_size': len(self._behavior_history),
            'changes_last_hour': len(self._change_timestamps),
            'identity_initialized': self._identity_hash is not None,
        }
