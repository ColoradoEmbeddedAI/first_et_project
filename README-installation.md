Requires setup 1B, 1C (1D if using the board) (setup v2)

# Installation Guide — ExecuTorch Toolchain Setup

This document covers **one-time environment setup** for this project:
building the ExecuTorch runtime with this project's op list for both the host
(Linux or macOS) and the Cortex-M4 target. Installing the tools and ExecuTorch
itself is done by the setup parts listed in Section 1. It is shared across any project in this repo that uses
ExecuTorch — you only need to do this once, then reuse the build for multiple
projects.

Both **Ubuntu 24.04** and **macOS** (13 Ventura or newer, Apple Silicon or
Intel) are supported. Where a step differs, platform-specific blocks are
labelled **Linux** and **macOS**; unlabelled steps are identical on both.

For project-specific usage (exporting the model, building/running
`first_et_project` itself), see [README.md](README.md).

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Build ExecuTorch for the Host](#2-build-executorch-for-the-host)
3. [Build ExecuTorch for the Board](#3-build-executorch-for-the-board)
4. [Rebuilding After Changing the Op Set](#4-rebuilding-after-changing-the-op-set)

---

## 1. Prerequisites

Do these setup parts first:

- Setup part 1B (ARM toolchain and Renode): ARM GCC, CMake and Ninja.
- Setup part 1C (ExecuTorch): the Python 3.12 virtual environment and the
  pinned ExecuTorch source and Python package.
- Setup part 1D (STM32F4 Discovery board), only if you flash and debug on
  the board.

This project also runs `xxd` at configure time. On Ubuntu, install it with
`sudo apt install xxd`. On macOS it comes with the Xcode Command Line Tools.

### Directory layout

The commands below assume the layout from setup part 1C, plus the two build
trees this guide adds:

```
~/executorch/
├── executorch/                  # ExecuTorch source (setup part 1C)
├── et-env/                      # Python virtual environment (setup part 1C)
└── executorch-build/
    ├── host/                    # ExecuTorch built for the host (Section 2)
    └── cortex-m4/               # ExecuTorch built for STM32 (Section 3)
```

> **Important:** Always activate the venv before running cmake or python
> scripts: `source ~/executorch/et-env/bin/activate`
>
> CMake's configure step calls Python to run ExecuTorch's code generation
> tools (`gen_oplist`, etc.). If it finds the system Python instead of the
> venv Python, you get `ModuleNotFoundError: No module named 'executorch'`.

**`nproc` does not exist on macOS.** Each `cmake --build … -j$(nproc)`
command below has a `# macOS` line using `-j$(sysctl -n hw.logicalcpu)`.
Run that one instead (plain `-j` also works).

---

## 2. Build ExecuTorch for the Host

```bash
source ~/executorch/et-env/bin/activate

cmake -S ~/executorch/executorch -B ~/executorch/executorch-build/host \
  -DCMAKE_BUILD_TYPE=Debug \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
  -DEXECUTORCH_BUILD_PORTABLE_OPS=ON \
  -DEXECUTORCH_BUILD_XNNPACK=OFF \
  -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF \
  -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=OFF \
  -DEXECUTORCH_SELECT_OPS_LIST="aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out"

cmake --build ~/executorch/executorch-build/host -j$(nproc)                       # Linux
# cmake --build ~/executorch/executorch-build/host -j$(sysctl -n hw.logicalcpu)   # macOS
```

The two commands are separate steps:

- `cmake -S … -B …` is only the **configure** step — it finishes in seconds
  to a minute and writes build files. Re-running it is near-instant.
- `cmake --build …` is the **compile** step — this is the one that takes
  15–30 minutes on first run (code generation is slow).

`nproc` is Linux-only; the commented `# macOS` line under each
`cmake --build` uses `sysctl -n hw.logicalcpu` instead. Plain `-j` (no count)
also works on either platform.

#### Harmless "Manually-specified variables were not used" warning

The configure step may end with, e.g.:

```
CMake Warning:
  Manually-specified variables were not used by the project:
    EXECUTORCH_BUILD_KERNELS_PORTABLE
```

This just means a `-D…` flag didn't match an option this ExecuTorch version
defines — usually a flag that was renamed or is only defined when some other
feature is enabled. It is safe to ignore as long as the underlying default
already matches the intent. In `release/1.2` the portable-kernels option is
`EXECUTORCH_BUILD_PORTABLE_OPS` (default `ON`), which is why the commands
above use that name. Confirm the build was configured correctly with:

```bash
cmake -LA -N ~/executorch/executorch-build/host | grep -E \
  'EXECUTORCH_BUILD_PORTABLE_OPS|EXECUTORCH_SELECT_OPS_LIST'
# Expected output includes:
# EXECUTORCH_BUILD_PORTABLE_OPS:BOOL=ON
# EXECUTORCH_SELECT_OPS_LIST:STRING=aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out
```

The `EXECUTORCH_SELECT_OPS_LIST` flag lists the ops needed by this project's
model. See [Section 4](#4-rebuilding-after-changing-the-op-set) if your model
needs different ops.

---

## 3. Build ExecuTorch for the Board

### Create the ARM toolchain file

ExecuTorch's release/1.2 branch does not ship a Cortex-M4 toolchain file.
Create it manually.  Note: replace /path/to/first_et_project with the path where your clone of this repo resides:

```bash
mkdir -p ~/executorch/executorch/cmake/toolchains
cp /path/to/first_et_project/arm-none-eabi.cmake \
   ~/executorch/executorch/cmake/toolchains/arm-none-eabi.cmake
```

Or create it with this content:

```cmake
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR arm)
set(CMAKE_C_COMPILER   arm-none-eabi-gcc)
set(CMAKE_CXX_COMPILER arm-none-eabi-g++)
set(CMAKE_ASM_COMPILER arm-none-eabi-gcc)
set(CMAKE_C_FLAGS_INIT
    "-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -mno-unaligned-access -fno-pic -fno-pie")
set(CMAKE_CXX_FLAGS_INIT
    "-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -mno-unaligned-access -fno-pic -fno-pie")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
```

### Configure and build

```bash
cmake -S ~/executorch/executorch -B ~/executorch/executorch-build/cortex-m4 \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/executorch/executorch/cmake/toolchains/arm-none-eabi.cmake \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF \
  -DEXECUTORCH_BUILD_HOST_TARGETS=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_PORTABLE_OPS=ON \
  -DEXECUTORCH_SELECT_OPS_LIST="aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out" \
  -DMAX_KERNEL_NUM=128 \
  -DEXECUTORCH_BUILD_XNNPACK=OFF \
  -DEXECUTORCH_XNNPACK_ENABLE_KLEIDI=OFF \
  -DEXECUTORCH_XNNPACK_SHARED_WORKSPACE=OFF \
  -DEXECUTORCH_BUILD_PTHREADPOOL=OFF \
  -DEXECUTORCH_BUILD_CPUINFO=OFF \
  -DPTHREADPOOL_ALLOW_DEPRECATED_API=OFF \
  -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF \
  -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_MODULE=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_THREADPOOL=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL=OFF

# Linux
cmake --build ~/executorch/executorch-build/cortex-m4 -j$(nproc) 
# MacOS
cmake --build ~/executorch/executorch-build/cortex-m4 -j$(sysctl -n hw.logicalcpu)   

# Build the selective kernels library (smaller than full portable_ops_lib)
# Linux
cmake --build ~/executorch/executorch-build/cortex-m4 \
  --target executorch_selected_kernels -j$(nproc)               
# MacOS
 cmake --build ~/executorch/executorch-build/cortex-m4 \
   --target executorch_selected_kernels -j$(sysctl -n hw.logicalcpu)    
```

### Flag reference

**Why so many `OFF` flags?** XNNPACK, pthreadpool, and cpuinfo all have
pthread dependencies that don't exist on bare-metal. They are enabled by
default in ExecuTorch and must be explicitly disabled:

```bash
-DEXECUTORCH_BUILD_XNNPACK=OFF
-DEXECUTORCH_XNNPACK_ENABLE_KLEIDI=OFF
-DEXECUTORCH_XNNPACK_SHARED_WORKSPACE=OFF
-DEXECUTORCH_BUILD_PTHREADPOOL=OFF
-DEXECUTORCH_BUILD_CPUINFO=OFF
-DPTHREADPOOL_ALLOW_DEPRECATED_API=OFF
-DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF
-DEXECUTORCH_BUILD_EXTENSION_THREADPOOL=OFF
```

After configuring, verify no XNNPACK components are still `ON`:

```bash
grep -i "xnnpack\|pthreadpool\|cpuinfo\|kleidi" \
  ~/executorch/executorch-build/cortex-m4/CMakeCache.txt | grep "=ON"
```

Should return nothing. If it doesn't, the build will fail with
`pthread_once_t`, `pthread_mutex_t`, or `pthread_t` errors.

**About `EXECUTORCH_SELECT_OPS_LIST`:** The ops listed here depend on your
model. Find which ops your model needs from the export script output (see
`models/export_model.py`). Use the `.out` variant names (e.g. `aten::mul.out`,
not `aten::mul.Tensor`) — ExecuTorch's portable kernels register under the
`.out` variants.

**`EXECUTORCH_SELECT_OPS_LIST` does NOT affect `portable_ops_lib`.** It only
affects `executorch_selected_kernels`. Always build and link
`executorch_selected_kernels` (not `portable_ops_lib`) for size-constrained
targets — the full `portable_ops_lib` with all ops exceeds 10MB and won't fit
in 1MB flash.

**About `MAX_KERNEL_NUM`:** ExecuTorch's operator registry
(`runtime/kernel/operator_registry.cpp`) reserves a fixed-size table for
registered kernels — `250 operators * 8 kernels/op = 2000` slots by default,
which costs real `.bss` on a Cortex-M4. `-DMAX_KERNEL_NUM=128` shrinks that
table to fit this project's tiny op list, saving RAM. **This flag only
belongs on the `cortex-m4` configure command, never on `host`'s.** The `host`
build whole-archives `portable_ops_lib`, which registers *every* portable op
unconditionally (~200+), regardless of `EXECUTORCH_SELECT_OPS_LIST` — capping
the table at 128 there makes registration overflow and hard-abort before
`main()` ever runs its inference.

Do **not** "fix" this by hand-editing the `kMaxOperators` constant in
`operator_registry.cpp` itself. That file is shared source
compiled into *every* ExecuTorch build tree on this machine (`host`,
`cortex-m4`, and anyone else's) — patching it directly silently breaks every
other tree's host-side inference the next time it's rebuilt, with no record
of why. `MAX_KERNEL_NUM` exists precisely so this can be scoped per build
tree via CMake instead; always use it as a `-D` flag on the specific
`cmake -S ... -B ...` configure command that needs it.

**`$HOME` vs `~`:** CMake does not expand `~` in `-D` arguments — it's shell
shorthand, and CMake receives it literally, producing errors like
`Could not find toolchain file: ~/executorch/...`. Use `$HOME` (expanded by
the shell) or a full absolute path instead. `CMakePresets.json` uses
`$env{HOME}`, the presets-syntax equivalent.

---

## 4. Rebuilding After Changing the Op Set

If you change the model (in a downstream project) such that it needs
different operators, you must update `EXECUTORCH_SELECT_OPS_LIST` and
reconfigure/rebuild **both** ExecuTorch build trees — the flag is baked into
generated code at configure time, so editing it requires a fresh `cmake`
configure, not just a rebuild.

```bash
source ~/executorch/et-env/bin/activate

# -j$(nproc) below is Linux; on macOS use -j$(sysctl -n hw.logicalcpu) or plain -j

# 1. Re-configure and rebuild the host tree with the new op list
cmake -S ~/executorch/executorch -B ~/executorch/executorch-build/host \
  -DEXECUTORCH_SELECT_OPS_LIST="aten::mul.out,aten::add.out,<...new ops...>" \
  # ...(all other flags from Section 2 unchanged)
cmake --build ~/executorch/executorch-build/host -j$(nproc)

# 2. Re-configure and rebuild the cortex-m4 tree with the new op list
cmake -S ~/executorch/executorch -B ~/executorch/executorch-build/cortex-m4 \
  -DEXECUTORCH_SELECT_OPS_LIST="aten::mul.out,aten::add.out,<...new ops...>" \
  # ...(all other flags from Section 3 unchanged)
cmake --build ~/executorch/executorch-build/cortex-m4 -j$(nproc)
cmake --build ~/executorch/executorch-build/cortex-m4 \
  --target executorch_selected_kernels -j$(nproc)
```

Then rebuild the project itself (see [README.md](README.md)) so it links
against the updated `executorch_selected_kernels`.

**Verify the new ops actually registered:**

```bash
grep "Kernel(" ~/executorch/executorch-build/cortex-m4/executorch_selected_kernels/RegisterCodegenUnboxedKernelsEverything.cpp
```

You should see one `Kernel(` line per selected op. If an op is missing, check
that you used the `.out` variant name.
