"""
Deep-Time Energy Management System
===================================

Implements energy management for nuclear (betavoltaic) powered
humanoid robots with lifespans exceeding 50 years.

Core Components:
    - BetavoltaicScheduler: Optimizes power consumption profiles
    - DeepTimeEnergyManager: Long-term energy strategy
    - PowerStateController: Manages Active/Dormant/Deep-Sleep states

Betavoltaic Power:
    Betavoltaic cells convert beta radiation from radioactive decay
    (e.g., Tritium, Nickel-63) directly to electricity. They provide:
    - Lifespan: 10-100+ years
    - Power density: µW to mW per cm²
    - No moving parts, highly reliable
    - Unaffected by environmental conditions

Power States:
    - Active: Full consciousness and motor function
    - Dormant: Reduced consciousness, minimal motor
    - Deep-Sleep: Near-zero power, memory preserved

Energy Strategy:
    Given the limited power of betavoltaic sources, the system
    must carefully balance consciousness operations, motor actions,
    and long-term survival over decades.

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Chapter 11: Long-Duration Power Systems.
"""

from eircl.energy_management.betavoltaic import BetavoltaicScheduler
from eircl.energy_management.manager import DeepTimeEnergyManager, PowerStateController

__all__ = [
    "BetavoltaicScheduler",
    "DeepTimeEnergyManager",
    "PowerStateController",
]
