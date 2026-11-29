# Hybrid Quantum-Classical Input Format (`.hybrid.cpp`)

A hybrid program is a single C++ source file containing explicitly marked compute regions and optional `@loop` directives. Regions are **not** auto-detected; every segment boundary and data dependency is declared explicitly.

---

## 1. Region Directive Grammar

```cpp
// @region name=<id> [kind=cpp|qasm] [device_hint=auto|cpu|gpu|qpu] [file=<path>] [inputs=<items>] [outputs=<items>]
... region body (C++ statements or inline OpenQASM if kind=qasm and file= omitted) ...
// @endregion
```

### Attributes
- `name=<id>` (**required**, unique): Identifier `[A-Za-z_][A-Za-z0-9_]*`.
- `kind=cpp|qasm` (optional, default `cpp`):
  - `cpp`: C/C++ statements wrapped into `extern "C" void kernel()` for MLIR feature extraction and LLVM/CUDA execution.
  - `qasm`: OpenQASM 2.0/3.0 circuit loaded from `file=<path>` (relative to the `.hybrid.cpp` file's directory) or from the region body.
- `device_hint=auto|cpu|gpu|qpu` (optional, default `auto`):
  - `auto`: Placement engine chooses among valid devices (`CPU`/`GPU` for `cpp`; `Quantum` for `qasm`).
  - `cpu` / `gpu` / `qpu`: Forces placement onto that target (validated against `kind`).
- `inputs=<items>` / `outputs=<items>` (optional, default `-`):
  - `-` denotes no data items.
  - Otherwise a comma-separated list of `<var>:<dtype>[<count>]` or scalar `<var>:<dtype>` (count `1`).
  - Supported `<dtype>` values: `double` (8 B), `float` (4 B), `int` / `int32` (4 B), `int64` / `long` (8 B), `uint32` (4 B), `bool` (1 B), `char` (1 B).

---

## 2. Loop Directive Grammar

```cpp
// @loop count=<N> regions=<r1>,<r2>,...
```

- `count=<N>`: Integer iteration count (`N >= 1`).
- `regions=<r1>,<r2>,...`: Comma-separated list of defined region names executed repeatedly as a group.

---

## 3. Shared Preamble & Data Flow

- `#include` and `#define` lines outside `@region` blocks are preserved as a shared C++ preamble for all `cpp` regions.
- Data edges `u -> v` are inferred whenever region `u` declares an item in `outputs` and a downstream region `v` declares the same item name in `inputs`.
- Circular dependencies across non-loop regions raise a line-numbered `HybridParseError`.
- Inside `cpp` regions, `inputs` and `outputs` variables are pre-declared as `static <dtype> <var>[<count>];` (or scalar `static <dtype> <var>;`) in the generated compilation unit if not already declared in the region.

---

## 4. Example

```cpp
// @region name=prep device_hint=auto inputs=- outputs=params:double[8]
for (int i = 0; i < 8; i++) {
  params[i] = 0.25 * (i + 1);
}
// @endregion

// @region name=circuit kind=qasm file=circuits/ansatz.qasm inputs=params:double[8] outputs=counts:int[16]
// @endregion

// @region name=optimize device_hint=auto inputs=counts:int[16] outputs=params:double[8]
double energy = 0.0;
for (int i = 0; i < 16; i++) {
  energy += (double)counts[i] * 0.01;
}
params[0] = energy;
// @endregion

// @loop count=10 regions=prep,circuit,optimize
```
