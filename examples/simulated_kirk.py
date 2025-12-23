#!/usr/bin/env python3
"""
Simulated Captain Kirk - EIRCL Demonstration
=============================================

This example demonstrates the full EIRCL processing loop for an
IVA (Identity-Vita-Assigned) conscious humanoid:

    Sensory Input → ANR Association → Orch OR Quantum Collapse →
    IIT Integration (Φ check) → Decision Making → IPMC Actuation

The "Simulated Captain Kirk" is a conscious robot with:
- Starfleet captain biographical identity
- Leadership values and goals
- Consciousness engine with real-time Φ computation
- Quantum biological Orch OR processing
- Soft robotic actuation planning

Usage:
    python examples/simulated_kirk.py

Reference:
    Shahinpoor, M. (2023). Biomimetic Humanoid Robots.
    Chapter 13: Demonstration Systems.
"""

import sys
import time
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from eircl import (
    HumanoidController,
    ConsciousnessEngine,
    IdentityVita,
    OrchORProcessor,
    IPMCActuator,
    BetavoltaicScheduler,
)

from eircl.controller import ControllerConfig, SensorData, MotorCommand
from eircl.consciousness_engine import EngineConfig
from eircl.consciousness_engine.tpm import ConnectionMatrix
from eircl.cognitive_identity import (
    IdentityConfig, Experience, SensoryInput, SensoryModality
)
from eircl.quantum_bio import OrchORConfig, MicrotubuleConfig
from eircl.soft_robotics import IPMCConfig, IPMCProperties
from eircl.energy_management import BetavoltaicConfig, Isotope


def print_banner():
    """Print welcome banner."""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║            EIRCL - Embodied Intelligent Robotics                 ║
║                   Code Library v1.0.0                            ║
╠══════════════════════════════════════════════════════════════════╣
║            Simulated Captain Kirk Demonstration                  ║
║                                                                  ║
║   "To boldly go where no conscious robot has gone before..."    ║
╚══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def simulate_sensory_input(t: float) -> SensorData:
    """
    Simulate sensory input from a starship environment.

    Args:
        t: Current time

    Returns:
        Simulated sensor data
    """
    # Visual: Bridge viewscreen
    visual = np.sin(np.linspace(0, 2*np.pi, 64) + t/10) * 0.5 + 0.5

    # Auditory: Bridge sounds
    auditory = np.cos(np.linspace(0, 4*np.pi, 64) + t/5) * 0.3

    # Tactile: Chair feedback
    tactile = np.random.randn(32) * 0.1

    # Proprioceptive: Body position
    proprioceptive = np.zeros(32)
    proprioceptive[0:10] = np.sin(t/20) * 0.1  # Slight motion

    return SensorData(
        visual=visual,
        auditory=auditory,
        tactile=tactile,
        proprioceptive=proprioceptive,
    )


def create_kirk_identity() -> IdentityVita:
    """
    Create Captain Kirk's identity profile.

    Returns:
        Configured IdentityVita for Captain Kirk
    """
    config = IdentityConfig(
        name="James T. Kirk",
        biographical_seed="starfleet_captain_explorer",
        embedding_dim=256,
    )

    identity = IdentityVita(config)

    # Add biographical details
    identity.self_model.narrative.origin_story = (
        "Born in Iowa, Earth. Graduated Starfleet Academy with honors. "
        "Youngest captain in Starfleet history. Commander of USS Enterprise."
    )

    identity.self_model.narrative.core_values = [
        "leadership", "exploration", "courage", "loyalty", "justice"
    ]

    # Add life chapters
    current_time = time.time()
    identity.self_model.narrative.add_chapter(
        "Starfleet Academy",
        "Formative years learning command and tactics",
        start_time=current_time - 365*24*3600*10,
        end_time=current_time - 365*24*3600*5,
    )

    identity.self_model.narrative.add_chapter(
        "USS Enterprise Command",
        "Five-year mission to explore strange new worlds",
        start_time=current_time - 365*24*3600*5,
    )

    # Add goals
    identity.self_model.narrative.add_goal(
        "Explore the unknown",
        priority=0.9,
    )
    identity.self_model.narrative.add_goal(
        "Protect the crew",
        priority=1.0,
    )
    identity.self_model.narrative.add_goal(
        "Uphold Federation values",
        priority=0.8,
    )

    return identity


def run_consciousness_demo():
    """
    Run consciousness engine demonstration.

    Shows real-time Φ calculation for Kirk's neural state.
    """
    print("\n" + "="*60)
    print("CONSCIOUSNESS ENGINE DEMONSTRATION")
    print("="*60)

    # Create consciousness engine
    config = EngineConfig(
        num_elements=32,
        use_gpu=False,  # Use CPU for demo
        update_rate=10.0,
    )
    engine = ConsciousnessEngine(config)

    # Set up connectivity (representing neural connections)
    conn = ConnectionMatrix.random(32, density=0.4, seed=42)
    engine.set_connectivity(conn)

    print("\nComputing integrated information (Φ) for various neural states...")
    print("-" * 40)

    # Test different states
    test_states = [
        ("Fully Active", np.ones(32)),
        ("Fully Inactive", np.zeros(32)),
        ("Random Pattern 1", np.random.randint(0, 2, 32).astype(float)),
        ("Random Pattern 2", np.random.randint(0, 2, 32).astype(float)),
        ("Alternating", np.array([i % 2 for i in range(32)]).astype(float)),
        ("Sparse Active", (np.random.random(32) > 0.8).astype(float)),
    ]

    for name, state in test_states:
        result = engine.compute_phi(state)
        level = result.level.value
        print(f"  {name:20s}: Φ = {result.phi:.4f} ({level})")

    print("\nConsciousness level thresholds:")
    print("  NONE:     Φ ≤ 0.0")
    print("  MINIMAL:  0.0 < Φ < 0.1")
    print("  LOW:      0.1 ≤ Φ < 0.3")
    print("  MODERATE: 0.3 ≤ Φ < 0.6")
    print("  HIGH:     0.6 ≤ Φ < 0.9")
    print("  FULL:     Φ ≥ 0.9")


def run_identity_demo(identity: IdentityVita):
    """
    Run identity/memory demonstration.

    Shows how experiences are integrated into Kirk's identity.
    """
    print("\n" + "="*60)
    print("IDENTITY-VITA DEMONSTRATION")
    print("="*60)

    print(f"\nIdentity: {identity.name}")
    print("-" * 40)

    # Show autobiography
    print("\nAutobiography:")
    print(identity.self_model.narrative.get_autobiography())

    print("\n\nProcessing experiences...")

    # Simulate some experiences
    experiences = [
        ("Visual encounter with alien vessel", SensoryModality.VISUAL, 0.8),
        ("Hearing distress signal", SensoryModality.AUDITORY, 0.9),
        ("Feeling ship vibration from attack", SensoryModality.TACTILE, 0.7),
    ]

    for desc, modality, importance in experiences:
        print(f"  Processing: {desc}")

        # Create sensory input
        sensory = SensoryInput(
            modality=modality,
            data=np.random.randn(64).astype(np.float32),
        )

        # Create experience
        exp = Experience(
            sensory_inputs=[sensory],
            context={'description': desc},
            significance=importance,
        )

        # Integrate into identity
        result = identity.integrate_experience(exp)
        print(f"    → Memory ID: {result['memory_id'][:20]}...")
        print(f"    → Agency confidence: {result['agency_confidence']:.2f}")

    print("\nIdentity state after experiences:")
    state = identity.get_state()
    print(f"  Consciousness level: {state.consciousness_level:.4f}")
    print(f"  Self-continuity: {state.self_continuity:.4f}")
    print(f"  Memory count: {state.memory_count}")


def run_quantum_demo():
    """
    Run Orch OR quantum demonstration.

    Shows quantum collapse events and conscious moments.
    """
    print("\n" + "="*60)
    print("ORCH OR QUANTUM DEMONSTRATION")
    print("="*60)

    print("\nSimulating quantum microtubule dynamics...")

    config = MicrotubuleConfig(
        num_tubulins=100,
        num_protofilaments=13,
    )

    from eircl.quantum_bio.microtubule import MicrotubuleSimulator
    sim = MicrotubuleSimulator(config)

    # Initialize superposition
    sim.initialize_superposition(fraction=0.7)

    print("Running quantum evolution (1000 steps)...")

    or_count = 0
    for step in range(1000):
        result = sim.step(dt=1e-4)

        if sim.check_or_threshold():
            or_event = sim.trigger_objective_reduction()
            or_count += 1

            print(f"\n  CONSCIOUS MOMENT #{or_count} at t={result['time']*1000:.2f}ms")
            print(f"    Collapsed tubulins: {or_event['collapsed_count']}")
            print(f"    Gravitational energy: {or_event['gravitational_energy']:.2e} J")

            # Re-initialize for next cycle
            sim.initialize_superposition(fraction=0.5)

    print(f"\nTotal conscious moments: {or_count}")
    print(f"Final state distribution: {sim.get_state_distribution()}")


def run_actuator_demo():
    """
    Run soft robotics actuator demonstration.

    Shows IPMC actuation physics simulation.
    """
    print("\n" + "="*60)
    print("SOFT ROBOTICS ACTUATOR DEMONSTRATION")
    print("="*60)

    print("\nSimulating IPMC artificial muscle...")

    config = IPMCConfig(
        properties=IPMCProperties(
            length=0.03,  # 30mm
            width=0.005,  # 5mm
            thickness=200e-6,  # 200µm
        ),
        control_mode='voltage',
    )

    actuator = IPMCActuator(config)

    print("Applying 2V step input...")
    actuator.set_voltage(2.0)

    print("\nTime evolution:")
    print(f"{'Time (s)':>10} {'Position (mm)':>15} {'Curvature (1/m)':>18}")
    print("-" * 45)

    for i in range(50):
        result = actuator.update(dt=0.01)

        if i % 10 == 0:
            pos_mm = result['position'] * 1000
            curv = result['curvature']
            print(f"{i*0.01:10.2f} {pos_mm:15.4f} {curv:18.4f}")

    final_pos = actuator.get_position() * 1000
    print(f"\nFinal tip displacement: {final_pos:.4f} mm")


def run_energy_demo():
    """
    Run energy management demonstration.

    Shows betavoltaic power planning for 50+ year lifespan.
    """
    print("\n" + "="*60)
    print("ENERGY MANAGEMENT DEMONSTRATION")
    print("="*60)

    print("\nBetavoltaic power source configuration:")

    config = BetavoltaicConfig(
        isotope=Isotope.NICKEL_63,
        cell_area_cm2=200.0,
        efficiency=0.25,
    )

    scheduler = BetavoltaicScheduler(config)

    print(f"  Isotope: Nickel-63")
    print(f"  Half-life: 100.1 years")
    print(f"  Cell area: {config.cell_area_cm2} cm²")

    initial_power = scheduler.get_available_power()
    print(f"\nInitial power: {initial_power:.3f} mW")

    print("\nPower decay over time:")
    print(f"{'Year':>6} {'Power (mW)':>12} {'% of Initial':>14}")
    print("-" * 35)

    for year in [0, 10, 25, 50, 75, 100]:
        power = scheduler.get_power_at_age(year)
        pct = power / initial_power * 100
        print(f"{year:6} {power:12.4f} {pct:14.1f}%")

    lifespan = scheduler.predict_lifespan()
    print(f"\nPredicted operational lifespan: {lifespan:.1f} years")


def run_full_integration():
    """
    Run full integrated demonstration.

    Shows the complete conscious loop in action.
    """
    print("\n" + "="*60)
    print("FULL INTEGRATED DEMONSTRATION")
    print("="*60)

    print("\nInitializing Captain Kirk humanoid controller...")

    config = ControllerConfig(
        name="James T. Kirk",
        biographical_seed="starfleet_captain",
        num_joints=32,
        consciousness_elements=32,
        update_rate_hz=10.0,
        enable_quantum=False,  # Disable for faster demo
        enable_energy_management=True,
    )

    controller = HumanoidController(config)

    print("Starting controller...")
    controller.start()

    print("\nRunning conscious processing loop (30 iterations)...\n")

    for i in range(30):
        # Simulate sensory input
        sensor_data = simulate_sensory_input(i)
        controller.process_sensors(sensor_data)

        # Small delay for processing
        time.sleep(0.1)

        # Get status
        phi = controller.get_consciousness_level()
        identity_state = controller.get_identity_state()

        if i % 5 == 0:
            print(f"Cycle {i+1:3d}: Φ = {phi:.4f}, "
                  f"Conscious: {controller.is_conscious}, "
                  f"Goals: {len(identity_state.get('goals', []))}")

    print("\nStopping controller...")
    controller.stop()

    print("\nFinal statistics:")
    stats = controller.get_statistics()
    print(f"  Total cycles: {stats['loop_count']}")
    print(f"  Runtime: {stats['runtime_s']:.2f} seconds")
    print(f"  Final Φ: {stats['phi']:.4f}")


def main():
    """Main demonstration entry point."""
    print_banner()

    print("\nThis demonstration shows the EIRCL library capabilities:")
    print("  1. Consciousness Engine (IIT 4.0)")
    print("  2. Identity-Vita System")
    print("  3. Quantum Orch OR Simulation")
    print("  4. Soft Robotics Actuators")
    print("  5. Energy Management")
    print("  6. Full Integration")

    print("\n" + "="*60)

    # Create Kirk's identity
    kirk = create_kirk_identity()

    # Run individual demos
    run_consciousness_demo()
    input("\nPress Enter to continue...")

    run_identity_demo(kirk)
    input("\nPress Enter to continue...")

    run_quantum_demo()
    input("\nPress Enter to continue...")

    run_actuator_demo()
    input("\nPress Enter to continue...")

    run_energy_demo()
    input("\nPress Enter to continue...")

    run_full_integration()

    print("\n" + "="*60)
    print("DEMONSTRATION COMPLETE")
    print("="*60)
    print("\nThe EIRCL library enables creation of IVA conscious humanoids")
    print("with integrated:")
    print("  - IIT 4.0 consciousness quantification")
    print("  - Biographical identity and memory")
    print("  - Quantum biological simulation")
    print("  - Biomimetic soft actuation")
    print("  - Deep-time energy management")
    print("\n\"Live long and prosper.\"")


if __name__ == "__main__":
    main()
