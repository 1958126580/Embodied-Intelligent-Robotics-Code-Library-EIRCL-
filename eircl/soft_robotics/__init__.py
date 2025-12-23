"""
Soft Robotics Physics Engine
=============================

Implements physics-based simulation and control for soft robotic
actuators used in biomimetic humanoid robots.

Core Components:
    - IPMCActuator: Ionic Polymer-Metal Composite actuators
    - SMAController: Shape Memory Alloy control
    - PoissonNernstPlanckSolver: PDE solver for IPMC physics
    - PreisachHysteresisModel: Hysteresis modeling for SMA
    - BiomimeticMotionPlanner: Fluid motion planning

IPMC Actuators:
    Ionic Polymer-Metal Composites bend when voltage is applied,
    due to ion migration within the polymer. They provide:
    - Large displacement
    - Low voltage operation (1-5V)
    - Biomimetic motion
    - Sensing capability (bidirectional)

SMA Actuators:
    Shape Memory Alloys contract when heated, returning to a
    remembered shape. They provide:
    - High force-to-weight ratio
    - Silent operation
    - Simple actuation mechanism
    - Hysteretic behavior

Real-time Requirement:
    All solvers are optimized for < 10ms response time to enable
    fluid biomimetic motion in humanoid robots.

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Chapters 8-10: Soft Robotic Actuation and Control.
"""

from eircl.soft_robotics.ipmc import IPMCActuator, PoissonNernstPlanckSolver
from eircl.soft_robotics.sma import SMAController, PreisachHysteresisModel
from eircl.soft_robotics.motion import BiomimeticMotionPlanner

__all__ = [
    "IPMCActuator",
    "PoissonNernstPlanckSolver",
    "SMAController",
    "PreisachHysteresisModel",
    "BiomimeticMotionPlanner",
]
