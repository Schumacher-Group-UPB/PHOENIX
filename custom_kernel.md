## Custom Kernel Development

PHOENIX is designed to allow users to customize its computational behavior by editing the kernels. While this requires some familiarity with the codebase, we’ve provided detailed instructions to make the process as straightforward as possible, even for those with limited C++ experience.

---

### Editing the Kernels

Since the JIT/DSL phase (B234 subplans 15+16) the physics kernels are authored as
hand-written Slang in the DSL kernel directory:

- **Kernel Source Directory**: [`kernels/dsl/`](kernels/dsl/)

The main physics file is [`kernels/dsl/gp_scalar.dsl`](kernels/dsl/gp_scalar.dsl)
(RK right-hand side, scalar + TE/TM × all feature flags); the Split-Step Fourier
kernels live in the SSFM trio (`gp_scalar_linear_fourier.dsl`,
`gp_scalar_nonlinear.dsl`, `gp_scalar_independent.dsl`). The halo / FFT-mask-shift /
reduction / Philox-RNG kernels live in the `fft_*.dsl` / `halo_*.dsl` /
`reduce_*.dsl` / `rng_*.dsl` / `noise_*.dsl` files.

#### Structure of a DSL Kernel

Each file is a small metadata block followed by a verbatim Slang body:

```
-- Input --
in_wf : complex64 | complex32 & matrix   # device buffer (complex, fp64 preferred)
g_c : float64 | float32                  # scalar param (vector-loaded)
-- Output --
out_wf : complex64 | complex32 & matrix
-- Kernel --
<verbatim Slang body>
```

- `& matrix` binds a device buffer; `& matrix*` binds a per-subgrid pointer array
  (halo kernels); `-- Shared --` declares per-block `groupshared` storage.
- Feature flags are baked as `#if PHOENIX_USE_*` blocks at compile time — editing
  the RK body automatically covers both RK and SSF only where they share a source.
- Complex math helpers come from the prelude
  [`include/dsl/prelude/complex.slang`](include/dsl/prelude/complex.slang)
  (`cadd`, `cmul`, `cmi_conjugate`, `cabs2`, ...).

---

### Adding Custom Variables

Adding new user-defined variables to the kernels is a two-step process. You’ll first define the variable in the program's parameter structure, then ensure it is parsed and accessible in the kernel.

#### Step 1: Define the Variable
Navigate to the **System Header File**:  
[`include/system/system_parameters.hpp`](include/system/system_parameters.hpp)

Find the `Parameters` struct and add your custom variable. There is a marked section for custom variable definitions, making it easy to locate.

**Examples**:
```cpp
real_number custom_var; // Define without a default value
real_number custom_var = 0.5; // Define with a default value
complex_number complex_var = {0.5, -0.5}; // Complex variable with default value 0.5 - 0.5i
```

#### Step 2: Parse the Variable
Navigate to the **System Initialization File**:  
[`source/system/system_initialization.cpp`](source/system/system_initialization.cpp)

Look for the designated location to add parsing logic. You can add a new command-line argument to set the variable's value dynamically when the program is executed.

**Examples**:
```cpp
if ((index = findInArgv("--custom_var", argc, argv)) != -1)
    p.custom_var = getNextInput(argv, argc, "custom_var", ++index);

if ((index = findInArgv("--custom_vars", argc, argv)) != -1) {
    p.custom_var_1 = getNextInput(argv, argc, "custom_var_1", ++index);
    p.custom_var_2 = getNextInput(argv, argc, "custom_var_2", index);
    p.custom_var_3 = getNextInput(argv, argc, "custom_var_3", index);
}
```

Once added, the variable must be exposed to the DSL kernels: declare its name in
the `.dsl` source's `-- Input --` section (with its accepted precisions) and return
its value from `JitRuntime::scalarValue()` (`include/backend/cuda/jit_runtime.hpp`).
The kernel body then reads it by name.

You can now pass this variable as the command-line argument 

```
--custom_var a
--custom_vars a b c
```

---

### Adding New Envelopes

Custom envelopes are useful for spatially varying initial conditions or parameter fields. This process involves defining the envelope, parsing it, and linking it to a matrix.

#### Step 1: Define the Envelope
Navigate to the **System Header File**:  
[`include/system/system_parameters.hpp`](include/system/system_parameters.hpp)

Locate the envelope definitions, marked with comments for easy identification. Add your envelope to the list.

**Example**:
```cpp
PC3::Envelope pulse, pump, mask, initial_state, fft_mask, potential, custom_envelope;
// Add your envelope to the end of this line
```

#### Step 2: Parse the Envelope
Navigate to the **System Initialization File**:  
[`source/system/system_initialization.cpp`](source/system/system_initialization.cpp)

Find the section where other envelopes are parsed, and add your envelope.

**Example**:
```cpp
custom_envelope = PC3::Envelope::fromCommandlineArguments(argc, argv, "customEnvelope", false);
// The name used for parsing the command line is "customEnvelope"
```

You can now pass this envelope as a command-line argument using:
```
--customEnvelope [evelope arguments]
```

#### Step 3: Initialize the Envelope
Navigate to the **Solver Initialization File**:  
[`source/solver/solver_initialization.cpp`](source/solver/solver_initialization.cpp)

Find the designated location for envelope evaluation and add your code. This step ensures the envelope’s values are transferred to the appropriate matrix.

**Example**:
```cpp
std::cout << "Initializing Custom Envelopes..." << std::endl;
if (system.custom_envelope.size() == 0) {
    std::cout << "No custom envelope provided." << std::endl;
} else {
    system.custom_envelope(matrix.custom_matrix_plus.getHostPtr(), PC3::Envelope::AllGroups, PC3::Envelope::Polarization::Plus, 0.0);
    if (system.p.use_twin_mode) {
        system.custom_envelope(matrix.custom_matrix_minus.getHostPtr(), PC3::Envelope::AllGroups, PC3::Envelope::Polarization::Minus, 0.0);
    }
}
```

The envelope will now initialize the custom matrix during runtime.

---

### Adding New Matrices

Matrices are declared in the **system definition file**, not in C++. The solver builds its
resource registry from the parsed system document, so a new matrix is a declaration — no core
code edit.

#### Step 1: Declare the Matrix
Add a line to the `-- Matrices --` section of your system file (a built-in under `systems/`, or
your own `--system ./my.system`):

```
custom_matrix_plus  : complex64 | complex32 & matrix & auxiliary & default 0.0
custom_matrix_minus : complex64 | complex32 & matrix & auxiliary & default 0.0 & only_when GUARD_TETM
```

- **Type**: one or more DSL types (`complex64 | complex32`, `float64 | float32`, `float16`, …),
  highest precision first.
- **Role**: `state` (integrated by the solver), `input`, `output` or `auxiliary`.
- **Attributes**: `& default <v>`, `& output [<file>]`, `& fft filter_by <mask>`, `& regen`,
  `& only_when <guard>`, `& normalize`, `& init <layer> …`.

#### Step 2: Initialize and Bind
Layered initialization (`& init envelope …`, `& init file …`, `& init copy …`) and `in()`/`out()`
accessors in the kernel blocks replace the old C++ wiring. An envelope is an `& envelope`-tagged
`input` matrix; declare one and populate it with `--envelope <slot> …`.

(The retired `MATRIX_LIST`/`DEFINE_MATRIX` hook has been removed.)

---

### Testing and Debugging

After making these changes:
1. **Compile the Code**: Rebuild the program using `make`.  
2. **Test Your Changes**: Run the executable with the new command-line arguments or input files.  
3. **Output the Results**: Use the matrix output functionality in `solver_output_matrices.cu` to inspect the results.

**Example**:
```cpp
system.filehandler.outputMatrixToFile(matrix.custom_matrix.getHostPtr(), system.p.N_x, system.p.N_y, header_information, "custom_matrix");
```

This outputs your matrix as a `.txt` file for easy analysis.

---

These instructions are designed to guide users through customizing the PHOENIX solver with minimal prior C++ experience. For further assistance, refer to existing code and comments within the files to better understand the structure. The compiler will flag errors, which can help identify and correct mistakes during the editing process.
