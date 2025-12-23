"""
Security Module - Identity Protection and Quantum-Resistant Crypto
===================================================================

Implements security measures for protecting IVA robot identity
against hijacking attacks and quantum adversaries.

Core Components:
    - IdentityProtectionSystem: Defends against identity hijacking
    - QuantumResistantCrypto: Post-quantum cryptographic primitives
    - SideChannelDefense: Protection against quantum side-channel attacks

Security Threats:
    - Identity Hijacking: Malicious takeover of robot consciousness
    - Quantum Attacks: Future quantum computers breaking classical crypto
    - Side-Channel Attacks: Extracting secrets via physical measurements
    - Man-in-the-Middle: Intercepting control communications

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Chapter 7: Security for Conscious Machines.
"""

from eircl.security.identity_protection import IdentityProtectionSystem
from eircl.security.quantum_crypto import QuantumResistantCrypto, SideChannelDefense

__all__ = [
    "IdentityProtectionSystem",
    "QuantumResistantCrypto",
    "SideChannelDefense",
]
