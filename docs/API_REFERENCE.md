# EIRCL API Reference

Complete API documentation for the Embodied Intelligent Robotics Code Library.

## Table of Contents

1. [HumanoidController](#humanoidcontroller)
2. [Consciousness Engine](#consciousness-engine)
3. [Cognitive Identity](#cognitive-identity)
4. [Quantum Biology](#quantum-biology)
5. [Soft Robotics](#soft-robotics)
6. [Energy Management](#energy-management)
7. [Security](#security)

---

## HumanoidController

Main integration class for controlling a conscious humanoid robot.

### Class: `HumanoidController`

```python
from eircl import HumanoidController, ControllerConfig

config = ControllerConfig(
    name="Kirk",
    biographical_seed="starfleet_captain",
    consciousness_elements=64,
    num_actuators=20
)
controller = HumanoidController(config)
```

#### Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config` | `ControllerConfig` | Required | Configuration object |

#### ControllerConfig Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | `str` | `"Unnamed"` | Identity name |
| `biographical_seed` | `str` | `None` | Initial identity seed |
| `consciousness_elements` | `int` | `64` | Number of IIT elements |
| `num_actuators` | `int` | `6` | Number of motor actuators |
| `enable_quantum` | `bool` | `True` | Enable Orch OR processing |
| `enable_energy_management` | `bool` | `True` | Enable power management |

#### Methods

##### `start() -> None`
Start the controller and all subsystems.

```python
controller.start()
```

##### `stop() -> None`
Stop the controller gracefully.

```python
controller.stop()
```

##### `get_consciousness_level() -> float`
Get the current integrated information (Φ) value.

```python
phi = controller.get_consciousness_level()
print(f"Φ = {phi:.4f}")
```

**Returns:** `float` - Φ value (0.0 = no consciousness, higher = more integrated)

##### `get_identity_state() -> Dict[str, Any]`
Get the current identity state.

```python
state = controller.get_identity_state()
print(f"Name: {state['name']}")
print(f"Continuity ID: {state['continuity_id']}")
```

**Returns:** Dictionary containing:
- `name`: Identity name
- `continuity_id`: Unique identity hash
- `narrative_summary`: Life story summary
- `memory_count`: Number of stored memories

##### `process_sensory_input(data: SensorData) -> Dict`
Process sensory input through the conscious loop.

```python
from eircl.controller import SensorData

data = SensorData(
    visual=visual_array,
    auditory=audio_array,
    proprioceptive=proprio_array,
    timestamp=time.time()
)
result = controller.process_sensory_input(data)
```

##### `conscious_step(sensor_data: SensorData) -> Dict`
Execute one full conscious loop iteration.

```python
result = controller.conscious_step(sensor_data)
print(f"Phi: {result['phi']}")
print(f"Decision: {result['decision']}")
```

##### `generate_motor_command(target: np.ndarray) -> MotorCommand`
Generate motor commands for target positions.

```python
target = np.array([0.1, 0.0, 0.2, 0.0, 0.0, 0.0])
command = controller.generate_motor_command(target)
```

##### `save_state(filepath: str) -> None`
Save controller state for persistence.

```python
controller.save_state("/path/to/state")
```

##### `load_state(filepath: str) -> HumanoidController`
Load controller from saved state (class method).

```python
controller = HumanoidController.load_state("/path/to/state")
```

---

## Consciousness Engine

Implementation of Integrated Information Theory (IIT 4.0).

### Class: `ConsciousnessEngine`

```python
from eircl.consciousness_engine import ConsciousnessEngine, ConsciousnessConfig

config = ConsciousnessConfig(
    num_elements=64,
    mip_algorithm='greedy',
    use_gpu=False
)
engine = ConsciousnessEngine(config)
```

#### ConsciousnessConfig Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `num_elements` | `int` | `64` | Number of system elements |
| `mip_algorithm` | `str` | `"greedy"` | MIP search algorithm |
| `use_gpu` | `bool` | `False` | Enable CUDA acceleration |
| `phi_metric` | `str` | `"emd"` | Distance metric for Φ |

#### Methods

##### `set_connectivity(matrix: np.ndarray) -> None`
Set the system connectivity matrix.

```python
connectivity = np.random.rand(64, 64)
engine.set_connectivity(connectivity)
```

##### `compute_phi(state: np.ndarray) -> PhiResult`
Compute integrated information for a state.

```python
state = np.random.randint(0, 2, 64)
result = engine.compute_phi(state)
print(f"Φ = {result.phi}")
print(f"Level: {result.level}")
print(f"MIP: {result.mip}")
```

**Returns:** `PhiResult` with fields:
- `phi`: Integrated information value
- `level`: `ConsciousnessLevel` enum
- `mip`: Minimum information partition
- `cause_repertoire`: Cause probability distribution
- `effect_repertoire`: Effect probability distribution

##### `get_state() -> ConsciousnessState`
Get current consciousness monitoring state.

```python
state = engine.get_state()
print(f"Phi history: {state.phi_history[-10:]}")
```

### Class: `TransitionProbabilityMatrix`

Generate TPMs for IIT analysis.

```python
from eircl.consciousness_engine.tpm import TransitionProbabilityMatrix, TPMConfig

config = TPMConfig(num_elements=32, noise_level=0.01)
tpm_gen = TransitionProbabilityMatrix(config)

connectivity = np.random.rand(32, 32)
tpm = tpm_gen.generate(connectivity)
# tpm.shape == (2**32, 32) - exponential in elements!
```

### Class: `MinimumInformationPartition`

Find the MIP for Φ calculation.

```python
from eircl.consciousness_engine.mip import MinimumInformationPartition, MIPAlgorithm

mip_search = MinimumInformationPartition(
    algorithm=MIPAlgorithm.GREEDY,
    max_iterations=1000
)

partition = mip_search.find(tpm, state)
print(f"Partition: {partition.parts}")
print(f"φ = {partition.phi}")
```

#### MIP Algorithms

| Algorithm | Complexity | Accuracy | Use Case |
|-----------|------------|----------|----------|
| `EXACT` | O(2^n) | 100% | n < 15 |
| `GREEDY` | O(n²) | ~90% | n < 100 |
| `SPECTRAL` | O(n³) | ~85% | n < 1000 |
| `ANNEALING` | O(n²) | ~95% | n < 500 |
| `GENETIC` | O(n²) | ~92% | n < 500 |

### Class: `PhiCalculator`

Low-level Φ computation.

```python
from eircl.consciousness_engine.phi_calculator import PhiCalculator

calculator = PhiCalculator(metric='emd')
phi = calculator.compute(
    cause_repertoire,
    effect_repertoire,
    partition
)
```

---

## Cognitive Identity

Identity-Vita-Assigned (IVA) cognitive architecture.

### Class: `IdentityVita`

```python
from eircl.cognitive_identity import IdentityVita, IdentityConfig

config = IdentityConfig(
    name="Kirk",
    biographical_seed="starfleet_captain"
)
identity = IdentityVita(config)
```

#### Methods

##### `integrate_experience(exp: Experience) -> Dict`
Integrate a new experience into identity.

```python
from eircl.cognitive_identity.identity_vita import Experience

exp = Experience(
    sensory_input=np.random.randn(64),
    context={'event': 'first_contact'},
    timestamp=time.time()
)
result = identity.integrate_experience(exp)
```

##### `introspect() -> Dict`
Get introspective summary of identity state.

```python
state = identity.introspect()
print(f"Name: {state['name']}")
print(f"Narrative: {state['narrative_summary']}")
```

##### `get_continuity_id() -> str`
Get unique identity continuity hash.

```python
id_hash = identity.get_continuity_id()
```

##### `save(filepath: str) -> None` / `load(filepath: str) -> IdentityVita`
Persist and restore identity.

### Class: `HebbianLearner`

Hebbian learning without backpropagation.

```python
from eircl.cognitive_identity.hebbian import HebbianLearner, HebbianConfig, LearningRule

config = HebbianConfig(
    input_dim=64,
    output_dim=32,
    learning_rate=0.01,
    rule=LearningRule.OJA
)
learner = HebbianLearner(config)

# Forward pass
output = learner.forward(input_vector)

# Hebbian update
learner.learn(pre_synaptic, post_synaptic)
```

#### Learning Rules

| Rule | Description | Properties |
|------|-------------|------------|
| `BASIC_HEBBIAN` | Δw = η·x·y | Unbounded growth |
| `OJA` | Δw = η·y·(x - y·w) | Normalized, PCA |
| `BCM` | Δw = η·y·(y - θ)·x | Selective, threshold |
| `COVARIANCE` | Δw = η·(x - x̄)·(y - ȳ) | Mean-subtracted |
| `STDP` | Δw = f(Δt) | Spike timing |
| `COMPETITIVE` | Winner-take-all | Sparse coding |
| `INSTAR` | Δw = η·y·(x - w) | Pattern completion |
| `OUTSTAR` | Δw = η·x·(y - w) | Pattern association |

### Class: `BiographicalMemory`

Episodic and semantic memory system.

```python
from eircl.cognitive_identity.memory import BiographicalMemory, MemoryConfig

config = MemoryConfig(
    episodic_capacity=10000,
    semantic_capacity=5000,
    working_memory_size=7
)
memory = BiographicalMemory(config)

# Store episodic memory
trace_id = memory.encode_episodic(
    content={'event': 'battle', 'location': 'bridge'},
    importance=0.9
)

# Retrieve by cue
memories = memory.retrieve(cue={'event': 'battle'}, k=5)

# Consolidate to semantic
memory.consolidate()
```

### Class: `SelfModel`

Self-representation including body schema, agency, and narrative.

```python
from eircl.cognitive_identity.self_model import SelfModel, SelfModelConfig

config = SelfModelConfig(
    name="Kirk",
    body_schema_dim=128,
    narrative_capacity=1000
)
self_model = SelfModel(config)

# Update body schema
self_model.update_body_schema(proprioceptive_data)

# Record action for agency tracking
self_model.record_action(action, predicted, actual)

# Add narrative event
self_model.add_narrative_event({'event': 'promotion', 'significance': 0.9})
```

---

## Quantum Biology

Orchestrated Objective Reduction (Orch OR) simulation.

### Class: `OrchORProcessor`

```python
from eircl.quantum_bio import OrchORProcessor, OrchORConfig

config = OrchORConfig(
    num_microtubules=1000,
    reduction_threshold=1e-25  # E = ℏ/t
)
processor = OrchORProcessor(config)

processor.start()
# ... let quantum processing run ...
moments = processor.get_recent_moments()
processor.stop()
```

#### Methods

##### `start() -> None` / `stop() -> None`
Control the quantum processing thread.

##### `trigger_reduction() -> ConsciousMoment`
Force an objective reduction event.

```python
moment = processor.trigger_reduction()
print(f"Timestamp: {moment.timestamp}")
print(f"Collapsed state: {moment.collapsed_state}")
```

##### `get_recent_moments(n: int = 10) -> List[ConsciousMoment]`
Get recent conscious moments.

### Class: `MicrotubuleSimulator`

Quantum simulation of microtubule dipole dynamics.

```python
from eircl.quantum_bio.microtubule import MicrotubuleSimulator, MicrotubuleConfig

config = MicrotubuleConfig(
    num_tubulins=1000,
    protofilament_count=13,
    temperature=310.0,
    decoherence_time=25e-3
)
simulator = MicrotubuleSimulator(config)

# Step simulation
simulator.step(dt=1e-12)

# Get coherence
coherence = simulator.get_coherence()

# Calculate gravitational self-energy
energy = simulator.calculate_gravitational_energy()
```

### Class: `QuantumKeyDistribution`

BB84 quantum key distribution for secure communication.

```python
from eircl.quantum_bio.qkd import QuantumKeyDistribution, QKDConfig

config = QKDConfig(
    key_length=256,
    error_threshold=0.11
)
qkd = QuantumKeyDistribution(config)

# Generate shared key
result = qkd.generate_key()
if result.success:
    key = result.key
    print(f"Shared key generated, error rate: {result.error_rate}")
```

---

## Soft Robotics

Physics-accurate soft actuator simulation.

### Class: `IPMCActuator`

Ionic Polymer-Metal Composite with Poisson-Nernst-Planck solver.

```python
from eircl.soft_robotics.ipmc import IPMCActuator, IPMCConfig

config = IPMCConfig(
    length=0.05,      # 5cm
    width=0.01,       # 1cm
    thickness=0.0002, # 200μm
    electrode_material='platinum'
)
actuator = IPMCActuator(config)

# Apply voltage
actuator.set_voltage(2.0)

# Update physics
result = actuator.update(dt=0.001)

# Get tip deflection
deflection = actuator.get_tip_deflection()
```

### Class: `SMAActuator`

Shape Memory Alloy with Preisach hysteresis model.

```python
from eircl.soft_robotics.sma import SMAActuator, SMAConfig, Phase

config = SMAConfig(
    length=0.1,
    diameter=0.001,
    material='NiTi',
    austenite_start=60,
    austenite_finish=80,
    martensite_start=50,
    martensite_finish=30
)
actuator = SMAActuator(config)

# Set temperature
actuator.set_temperature(90)
actuator.update(dt=0.01)

# Check phase
print(f"Phase: {actuator.phase}")  # Phase.AUSTENITE
```

### Class: `CentralPatternGenerator`

CPG for rhythmic locomotion patterns.

```python
from eircl.soft_robotics.motion import CentralPatternGenerator, CPGConfig

config = CPGConfig(
    num_oscillators=4,
    intrinsic_frequency=1.5,
    coupling_strength=0.5,
    phase_bias=np.array([0, np.pi/2, np.pi, 3*np.pi/2])
)
cpg = CentralPatternGenerator(config)

# Step and get output
output = cpg.step(dt=0.01)
```

### Class: `BiomimeticMotionPlanner`

Integrated motion planning.

```python
from eircl.soft_robotics.motion import BiomimeticMotionPlanner, MotionConfig

config = MotionConfig(
    num_joints=6,
    cpg_frequency=1.0,
    max_velocity=1.0,
    max_acceleration=5.0
)
planner = BiomimeticMotionPlanner(config)

# Plan reaching motion
target = np.array([0.5, 0.3, 0.2, 0.0, 0.0, 0.0])
trajectory = planner.plan_reach(target, duration=1.0)
```

---

## Energy Management

Deep-time betavoltaic power management.

### Class: `BetavoltaicScheduler`

```python
from eircl.energy_management.betavoltaic import (
    BetavoltaicScheduler, BetavoltaicConfig, Isotope
)

config = BetavoltaicConfig(
    isotope=Isotope.NICKEL_63,  # 100.1 year half-life
    initial_activity_Ci=10.0,
    conversion_efficiency=0.25
)
scheduler = BetavoltaicScheduler(config)

# Get power at time t
power_now = scheduler.get_power(t_years=0)
power_50yr = scheduler.get_power(t_years=50)

# Mission feasibility
years = scheduler.mission_feasibility(
    min_power=0.001,  # 1mW minimum
    max_years=100
)
```

#### Isotopes

| Isotope | Half-Life | Max β Energy | Notes |
|---------|-----------|--------------|-------|
| `TRITIUM` | 12.32 yr | 18.6 keV | Higher initial power |
| `NICKEL_63` | 100.1 yr | 67 keV | Best for 50+ year missions |
| `PROMETHIUM_147` | 2.62 yr | 225 keV | High power, short duration |

### Class: `DeepTimeEnergyManager`

Long-term power state management.

```python
from eircl.energy_management.manager import (
    DeepTimeEnergyManager, EnergyManagerConfig, PowerState
)

config = EnergyManagerConfig(
    mission_duration_years=50,
    min_consciousness_duty_cycle=0.1
)
manager = DeepTimeEnergyManager(config)

# Generate wake/sleep schedule
schedule = manager.generate_wake_schedule(
    total_years=50,
    duty_cycle=0.2,
    pattern='distributed'
)

# Get recommended power state
state = manager.get_recommended_state()
```

#### Power States

| State | Description | Power Consumption |
|-------|-------------|-------------------|
| `ACTIVE` | Full consciousness | 100% |
| `DORMANT` | Reduced awareness | 10% |
| `DEEP_SLEEP` | Minimal function | 1% |
| `EMERGENCY` | Critical only | 0.1% |

---

## Security

Identity protection and quantum-resistant cryptography.

### Class: `IdentityProtectionSystem`

```python
from eircl.security.identity_protection import (
    IdentityProtectionSystem, ProtectionConfig
)

config = ProtectionConfig(
    checkpoint_interval=60,
    anomaly_threshold=0.8,
    lockdown_threshold=3
)
system = IdentityProtectionSystem(config)

# Create checkpoint
checkpoint_id = system.create_checkpoint(identity_state)

# Verify identity
result = system.verify_identity(current_state)
if not result.verified:
    print(f"Anomaly detected: {result.anomaly_score}")

# Detect anomalies
anomaly = system.detect_anomaly(behavior)
```

### Class: `QuantumResistantCrypto`

Post-quantum cryptographic primitives.

```python
from eircl.security.quantum_crypto import QuantumResistantCrypto, LatticeParams

params = LatticeParams(n=256, q=7681, sigma=3.0)
crypto = QuantumResistantCrypto(params)

# Generate keys
public_key, private_key = crypto.generate_keypair()

# Encrypt/Decrypt
ciphertext = crypto.encrypt(public_key, message)
plaintext = crypto.decrypt(private_key, ciphertext)

# Sign/Verify
signature = crypto.hash_based_sign(private_key, message)
valid = crypto.hash_based_verify(public_key, message, signature)
```

### Class: `SideChannelDefense`

Protection against side-channel attacks.

```python
from eircl.security.quantum_crypto import SideChannelDefense

defense = SideChannelDefense(noise_level=0.001)

# Constant-time comparison
equal = defense.constant_time_compare(a, b)

# Value masking
masked, mask = defense.mask_value(sensitive_data)
original = defense.unmask_value(masked, mask)

# Random timing noise
defense.random_delay()
```

---

## Constants and Enums

### Physical Constants

```python
from eircl.quantum_bio.microtubule import HBAR, KB, G, C

HBAR = 1.054571817e-34  # Reduced Planck constant (J·s)
KB = 1.380649e-23       # Boltzmann constant (J/K)
G = 6.67430e-11         # Gravitational constant
C = 299792458           # Speed of light (m/s)
```

### ConsciousnessLevel Enum

```python
from eircl.consciousness_engine.engine import ConsciousnessLevel

class ConsciousnessLevel(Enum):
    NONE = 0       # Φ = 0
    MINIMAL = 1    # Φ < 0.1
    LOW = 2        # Φ < 0.3
    MODERATE = 3   # Φ < 0.5
    HIGH = 4       # Φ < 0.8
    FULL = 5       # Φ >= 0.8
```

### Phase Enum (SMA)

```python
from eircl.soft_robotics.sma import Phase

class Phase(Enum):
    MARTENSITE = "martensite"
    AUSTENITE = "austenite"
    MIXED = "mixed"
```

---

## Error Handling

All EIRCL components raise descriptive exceptions:

```python
from eircl.exceptions import (
    ConsciousnessError,
    IdentityError,
    EnergyError,
    SecurityError
)

try:
    result = engine.compute_phi(invalid_state)
except ConsciousnessError as e:
    print(f"Consciousness computation failed: {e}")
```

---

## Thread Safety

Components that support concurrent access:
- `ConsciousnessEngine` - Thread-safe Φ computation
- `OrchORProcessor` - Background thread processing
- `BiographicalMemory` - Concurrent read/write
- `IdentityProtectionSystem` - Thread-safe verification

Use context managers where applicable:

```python
with controller.consciousness_lock:
    phi = controller.compute_phi(state)
```
