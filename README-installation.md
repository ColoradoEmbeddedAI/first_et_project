Requires setup 1B, 1C (1D if using the board) (setup v2)

# Installation Guide — This Project's ExecuTorch Kernels

This document covers the **one-time setup** for this project: building the
ExecuTorch kernels library with this project's op list, for the host and for
the Cortex-M4. Installing the tools and ExecuTorch itself (including the
shared runtime builds and the Cortex-M4 toolchain file) is done by the setup
parts listed in Section 1.

**Ubuntu 24.04**, **WSL2 Ubuntu 24.04** and **macOS on Apple Silicon** are
supported. Where a step differs, it says so; otherwise the steps are the same
on all of them.

For project-specific usage (exporting the model, building/running
`first_et_project` itself), see [README.md](README.md).

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Build the Kernels Library for the Host](#2-build-the-kernels-library-for-the-host)
3. [Build the Kernels Library for the Board](#3-build-the-kernels-library-for-the-board)
4. [Rebuilding After Changing the Op Set](#4-rebuilding-after-changing-the-op-set)

---

## 1. Prerequisites

Do these setup parts first:

- Setup part 1B (ARM toolchain and Renode): ARM GCC, CMake and Ninja.
- Setup part 1C (ExecuTorch): the Python 3.12 virtual environment, the
  pinned ExecuTorch source and Python package, the shared ExecuTorch builds
  in `~/executorch/executorch-build/host` and `cortex-m4`, and the Cortex-M4
  toolchain file (step 7). This repo's `arm-none-eabi.cmake` is the same
  file; you don't need to copy it again.
- Setup part 1D (STM32F4 Discovery board), only if you flash and debug on
  the board.

This project also runs `xxd` at configure time. On Ubuntu and WSL, install it
with `sudo apt install xxd`. On macOS it comes with the Xcode Command Line
Tools.

### Why a separate kernels library?

ExecuTorch runs a model by calling one kernel per operator. A selective build
compiles only the kernels a model uses into
`libexecutorch_selected_kernels.a`. The shared trees from setup 1C use a
deliberately short op list, and every project builds its own kernels library
in its own tree, so projects don't overwrite each other's op lists. This
project's model needs:

```
aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out
```

`CMakePresets.json` links the kernels library from this project's trees
(`ET_KERNELS_DIR`) and every other ExecuTorch library (`libexecutorch.a`,
`libportable_kernels.a`, ...) from the shared trees (`EXECUTORCH_BUILD_DIR`).
The setup repo's how-to "Build only the ExecuTorch kernels a model needs"
(`howtos/executorch-selective-build.md`) explains each flag.

### Directory layout

```
~/executorch/
├── executorch/                  # ExecuTorch source (setup part 1C)
├── et-env/                      # Python virtual environment (setup part 1C)
└── executorch-build/
    ├── host/                    # shared host runtime (setup part 1C)
    ├── cortex-m4/               # shared Cortex-M4 runtime (setup part 1C)
    ├── host-first_et/           # this project's host kernels (Section 2)
    └── cortex-m4-first_et/      # this project's Cortex-M4 kernels (Section 3)
```

> **Important:** Always activate the venv before running cmake or python
> scripts: `source ~/executorch/et-env/bin/activate`
>
> CMake's configure step calls Python to run ExecuTorch's code generation
> tools (`gen_oplist`, etc.). If it finds the system Python instead of the
> venv Python, you get `ModuleNotFoundError: No module named 'executorch'`.

**`nproc` does not exist on macOS.** On macOS, replace `-j$(nproc)` in the
build commands below with `-j$(sysctl -n hw.logicalcpu)` (plain `-j` also
works).

---

## 2. Build the Kernels Library for the Host

```bash
source ~/executorch/et-env/bin/activate
OPS="aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out"

cmake -S ~/executorch/executorch -B ~/executorch/executorch-build/host-first_et \
  -DCMAKE_BUILD_TYPE=Debug \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
  -DEXECUTORCH_BUILD_PORTABLE_OPS=ON \
  -DEXECUTORCH_BUILD_XNNPACK=OFF \
  -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF \
  -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=OFF \
  -DEXECUTORCH_SELECT_OPS_LIST="$OPS"
cmake --build ~/executorch/executorch-build/host-first_et \
  --target executorch_selected_kernels -j$(nproc)
```

These are the host options of setup part 1C, step 6, with this project's op
list and its own `-B` folder. Only the `executorch_selected_kernels` target is
built, so this takes a few minutes, not the full runtime build.

The configure step may end with a harmless warning that "Manually-specified
variables were not used by the project".

Do **not** add `-DMAX_KERNEL_NUM=128` to a host build. It belongs only on the
Cortex-M4 configure command (Section 3). Setup part 1C uses it only for
Cortex-M builds: a host program that registers every portable kernel
overflows the smaller table and aborts before `main()` runs.

---

## 3. Build the Kernels Library for the Board

Use the same `OPS` as in Section 2 (set it again if this is a new terminal):

```bash
source ~/executorch/et-env/bin/activate
OPS="aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out"

cmake -S ~/executorch/executorch -B ~/executorch/executorch-build/cortex-m4-first_et \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/executorch/executorch/cmake/toolchains/arm-none-eabi.cmake \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF \
  -DEXECUTORCH_BUILD_HOST_TARGETS=OFF \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_PORTABLE_OPS=ON \
  -DEXECUTORCH_SELECT_OPS_LIST="$OPS" \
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
cmake --build ~/executorch/executorch-build/cortex-m4-first_et \
  --target executorch_selected_kernels -j$(nproc)
```

These are the options of setup part 1C, step 7, with this project's op list
and its own `-B` folder. Use `$HOME`, not `~`, inside `-D` options: CMake
does not expand `~` and fails with `Could not find toolchain file:
~/executorch/...`. (`CMakePresets.json` uses `$env{HOME}`, the presets
equivalent.)

Check that the three ops went in:

```bash
grep "Kernel(" ~/executorch/executorch-build/cortex-m4-first_et/executorch_selected_kernels/RegisterCodegenUnboxedKernelsEverything.cpp
```

You should see one `Kernel(` line per op (three here). If an op is missing,
check that you used its `.out` name.

### Flag notes

**Why so many `OFF` flags?** XNNPACK, pthreadpool and cpuinfo need threads,
which a bare-metal Cortex-M4 does not have. They are on by default. If any of
them stays on, the build fails with `pthread_once_t`, `pthread_mutex_t` or
`pthread_t` errors. To check, this should print nothing:

```bash
grep -i "xnnpack\|pthreadpool\|cpuinfo\|kleidi" \
  ~/executorch/executorch-build/cortex-m4-first_et/CMakeCache.txt | grep "=ON"
```

**`EXECUTORCH_SELECT_OPS_LIST` uses `.out` names** (e.g. `aten::mul.out`,
not `aten::mul.Tensor`): ExecuTorch's portable kernels register under the
`.out` variants. `models/export_model.py` prints the ops the model uses. The
list only affects `executorch_selected_kernels`, not `portable_ops_lib`;
always link `executorch_selected_kernels` for the board, because the full
`portable_ops_lib` is larger than the 1 MB flash.

**About `MAX_KERNEL_NUM`:** ExecuTorch's operator registry
(`runtime/kernel/operator_registry.cpp`) reserves a fixed-size table for
registered kernels, `250 operators * 8 kernels/op = 2000` slots by default,
which costs real `.bss` on a Cortex-M4. `-DMAX_KERNEL_NUM=128` shrinks that
table to fit this project's tiny op list. Do **not** instead hand-edit the
`kMaxOperators` constant in `operator_registry.cpp`: that file is compiled
into every ExecuTorch build tree on the machine, and patching it breaks the
host trees the next time they are rebuilt. `MAX_KERNEL_NUM` scopes the
change to one build tree.

---

## 4. Rebuilding After Changing the Op Set

The op list is fixed when CMake configures a build tree, so a new op list
needs a new configure, not just a rebuild. If you change the model so that it
needs different operators:

1. Set `OPS` to the new list (the `.out` names, comma-separated, no spaces).
2. Run the two commands of Section 2 again (configure and build the host
   kernels).
3. Run the two commands of Section 3 again (configure and build the
   Cortex-M4 kernels), and check the `Kernel(` lines.
4. Rebuild the project itself (see [README.md](README.md)) so it links
   against the new libraries.

Only the changed kernels recompile. If anything looks stale, delete this
project's tree (`rm -rf ~/executorch/executorch-build/cortex-m4-first_et`,
or `host-first_et`) and configure it from scratch. Leave the shared `host`
and `cortex-m4` trees alone: other projects use them.
