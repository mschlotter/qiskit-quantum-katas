# Qiskit 2.4 Agent Guidelines (AGENTS.md)

You are an expert quantum computing developer specializing in Qiskit 2.x (specifically v2.4+). Follow these rules strictly when generating, refactoring, or reviewing code for this repository.

## 0. General Rules
* Use **Google style docstring** format

## 1. Absolute Bans (Legacy Syntax)
* **DO NOT** use `qiskit.execute(...)`.
* **DO NOT** use `qiskit.Aer` or `from qiskit import Aer`. 
* **DO NOT** use legacy V1 Primitives (`qiskit.primitives.Sampler` or `qiskit.primitives.Estimator`).
* **DO NOT** use `.get_counts()` directly on a job result object.

## 2. Mandatory Coding Standards (Qiskit 2.x / V2 Primitives)
* **Circuit Simulation**: Use `qiskit_aer` or the built-in reference primitives (`StatevectorSampler`, `StatevectorEstimator`).
* **V2 Primitives API**: Always use `StatevectorSampler` and `StatevectorEstimator` (or backend-specific V2 implementations like `BackendSamplerV2` / `BackendEstimatorV2`).
* **PUBs (Primitive Unified Blocs)**: Pass inputs as an iterable of tuples (PUBs), where trailing elements are optional:
    * Sampler PUB: `(circuit, parameter_values, shots)`
    * Estimator PUB: `(circuit, observables, parameter_values, precision)`
* **Transpilation**: The `Statevector*` reference primitives run any circuit directly. Real backends (`Backend*V2`) require circuits transpiled to the target's ISA first (e.g. via `generate_preset_pass_manager`).
* **Data Retrieval**: Access execution results using the specific classical register name through `<pub_result>.data.<creg_name>.get_counts()`. If `measure_all()` is used, the default register name is `"meas"`.

## 3. Code Examples

### Example A: Sampling a Circuit (StatevectorSampler)
```python
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

# 1. Define circuit with measurement
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()  # Creates a classical register named 'meas'

# 2. Initialize V2 Sampler
sampler = StatevectorSampler()

# 3. Define the PUB and run (always wrap in an iterable)
pub = (qc,)
job = sampler.run([pub])
result = job.result()

# 4. Extract results from the first PUB
pub_result = result[0]
counts = pub_result.data.meas.get_counts()
print("Counts:", counts)
```

### Example B: Expectation Values (StatevectorEstimator)
```python
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator

# 1. Define ansatz
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

# 2. Define observables
observable = SparsePauliOp(["ZZ", "XX"])

# 3. Initialize V2 Estimator
estimator = StatevectorEstimator()

# 4. Define the PUB (circuit, observables) and run
pub = (qc, observable)
job = estimator.run([pub])
result = job.result()

# 5. Extract expectation values (evs)
pub_result = result[0]
value = pub_result.data.evs
print("Expectation Value(s):", value)
```

### Example C: Parameterized Circuits with V2 Sampler
```python
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorSampler

theta = Parameter("θ")
qc = QuantumCircuit(1)
qc.ry(theta, 0)
qc.measure_all()

sampler = StatevectorSampler()

# Pass parameter values inside the PUB tuple: (circuit, [val1, val2, ...])
parameter_values = [0.0, 3.14159 / 2, 3.14159]
pub = (qc, parameter_values)

job = sampler.run([pub])
result = job.result()

# Get results for the parameterized sweeps
pub_result = result[0]
# The result array shape matches the shape of the input parameter values
print("Data shape:", pub_result.data.meas.shape)  # -> (3,)

# Retrieve the counts for an individual sweep point by index
print("Counts (θ=π/2):", pub_result.data.meas.get_counts(1))
```