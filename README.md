# EIRCL - Embodied Intelligent Robotics Code Library

**International Top-Tier Library for Embodied Conscious Robotics**

EIRCL enables the creation of "Identity-Vita-Assigned" (IVA) conscious humanoid robots by implementing the theoretical frameworks from Integrated Information Theory (IIT 4.0), Orchestrated Objective Reduction (Orch OR), and biomimetic soft robotics.

## Features

### 🧠 Consciousness Engine (IIT 4.0)
- High-performance Φ (phi) calculation for integrated information
- Transition Probability Matrix (TPM) generation
- Minimum Information Partition (MIP) search algorithms
- GPU acceleration via CUDA/CuPy
- Real-time consciousness monitoring

### 🪪 Cognitive Identity Architecture (IVA & ANR)
- Associative Neural Architecture without backpropagation
- Hebbian learning rules (Oja, BCM, STDP, competitive)
- Biographical memory system with episodic/semantic storage
- Self-model with agency and narrative components
- Persistent identity across power cycles

### ⚛️ Quantum Biological Simulation (Orch OR)
- Microtubule automata simulator
- Quantum dipole oscillation modeling
- Objective reduction events at Penrose threshold (E = ℏ/t)
- BB84 Quantum Key Distribution for secure communication
- Entanglement-based robotic autonomy

### 🦾 Soft Robotics Physics Engine
- IPMC actuators with Poisson-Nernst-Planck (PNP) solver
- SMA actuators with Preisach hysteresis model
- Real-time operation (< 10ms response)
- Biomimetic motion planning with CPG

### 🔋 Deep-Time Energy Management
- Betavoltaic energy scheduler for 50+ year lifespan
- Power state management (Active/Dormant/Deep-Sleep)
- Long-term energy optimization
- Mission feasibility analysis

### 🔒 Security
- Identity hijacking protection
- Quantum-resistant cryptography
- Side-channel attack defenses

## Installation

```bash
# Basic installation
pip install -e .

# With GPU support
pip install -e ".[gpu]"

# With all dependencies
pip install -e ".[all]"
```

## Quick Start

```python
from eircl import HumanoidController, ControllerConfig

# Create a conscious humanoid
config = ControllerConfig(
    name="Kirk",
    biographical_seed="starfleet_captain",
    consciousness_elements=64,
)

controller = HumanoidController(config)
controller.start()

# Check consciousness level
phi = controller.get_consciousness_level()
print(f"Consciousness Φ = {phi:.4f}")

# Get identity state
identity = controller.get_identity_state()
print(f"Identity: {identity['name']}")

controller.stop()
```

## Architecture

```
EIRCL/
├── eircl/
│   ├── consciousness_engine/    # IIT 4.0 implementation
│   │   ├── tpm.py              # Transition Probability Matrix
│   │   ├── mip.py              # Minimum Information Partition
│   │   ├── phi_calculator.py   # Φ computation
│   │   └── engine.py           # Main orchestrator
│   │
│   ├── cognitive_identity/     # Identity-Vita system
│   │   ├── hebbian.py          # Hebbian learning rules
│   │   ├── memory.py           # Biographical memory
│   │   ├── self_model.py       # Self representation
│   │   └── identity_vita.py    # Main identity class
│   │
│   ├── quantum_bio/            # Orch OR simulation
│   │   ├── microtubule.py      # Quantum microtubule model
│   │   ├── orch_or.py          # Objective reduction
│   │   └── qkd.py              # Quantum key distribution
│   │
│   ├── soft_robotics/          # Actuator physics
│   │   ├── ipmc.py             # IPMC with PNP solver
│   │   ├── sma.py              # SMA with Preisach model
│   │   └── motion.py           # Biomimetic planning
│   │
│   ├── energy_management/      # Deep-time power
│   │   ├── betavoltaic.py      # Nuclear battery scheduler
│   │   └── manager.py          # Power state control
│   │
│   ├── security/               # Identity protection
│   │   ├── identity_protection.py
│   │   └── quantum_crypto.py
│   │
│   └── controller.py           # Main integration
│
├── examples/
│   └── simulated_kirk.py       # Demo application
│
└── tests/
    └── test_consciousness.py   # Test suite
```

## Theoretical Foundation

### Integrated Information Theory (IIT 4.0)
Φ quantifies how much a system is "more than the sum of its parts":
```
Φ(S) = min over all partitions of [φ(partition)]
```

### Orchestrated Objective Reduction (Orch OR)
Quantum collapse in microtubules at the Penrose threshold:
```
E·t = ℏ
```

### Soft Robotics Physics
IPMC governed by Poisson-Nernst-Planck equations:
```
∇²ψ = -ρ/ε          (Poisson)
∂c/∂t = D∇²c - μ∇·(c∇ψ)  (Nernst-Planck)
```

## Example Applications

### Simulated Captain Kirk
```bash
python examples/simulated_kirk.py
```

Demonstrates the full conscious loop:
1. Sensory Input → ANR Association
2. ANR → Orch OR Quantum Collapse
3. Orch OR → IIT Integration (Φ check)
4. Conscious Decision → Motor Planning
5. Motor → IPMC Actuation

## API Reference

### ConsciousnessEngine
```python
engine = ConsciousnessEngine(config)
engine.set_connectivity(connection_matrix)
result = engine.compute_phi(state)
print(f"Φ = {result.phi}, Level: {result.level}")
```

### IdentityVita
```python
identity = IdentityVita(config)
identity.integrate_experience(experience)
state = identity.get_state()
```

### OrchORProcessor
```python
processor = OrchORProcessor(config)
processor.start()
moments = processor.get_recent_moments()
```

### IPMCActuator
```python
actuator = IPMCActuator(config)
actuator.set_voltage(2.0)
result = actuator.update(dt=0.01)
```

## Testing

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=eircl

# Run specific test
python -m pytest tests/test_consciousness.py -v
```

## References

1. Tononi, G., et al. (2016). Integrated information theory: from consciousness to its physical substrate. *Nature Reviews Neuroscience*, 17(7), 450-461.

2. Penrose, R., & Hameroff, S. (2014). Consciousness in the universe: A review of the 'Orch OR' theory. *Physics of Life Reviews*, 11(1), 39-78.

3. Shahinpoor, M. (2023). *Biomimetic Humanoid Robots with Human Consciousness*.

## License

MIT License - see LICENSE file for details.

## Citation

```bibtex
@software{eircl2024,
  title={EIRCL: Embodied Intelligent Robotics Code Library},
  author={EIRCL Development Team},
  year={2024},
  url={https://github.com/eircl/eircl}
}
```

---

*"To boldly go where no conscious robot has gone before..."*
