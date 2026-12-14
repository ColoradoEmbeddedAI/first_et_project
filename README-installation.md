Requires setup 1B, 1C (1D if using the board) (setup v2)

# Installation Guide — ExecuTorch for This Project

**Nothing to build beyond the setup parts.** Setup part 1C builds shared
ExecuTorch trees whose op list (`ET_BASE_OPS` in the setup repo's
`pins.env`) is exactly the three ops this project's model uses, so
`cmake --preset host` and `cmake --preset stm32` work as soon as setup 1C is
done. This document explains how the project finds ExecuTorch, and what to do
if you change the model so that it needs other operators.

**Ubuntu 24.04**, **WSL2 Ubuntu 24.04** and **macOS on Apple Silicon** are
supported. Where a step differs, it says so; otherwise the steps are the same
on all of them.

For project-specific usage (exporting the model, building/running
`first_et_project` itself), see [README.md](README.md).

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Changing the Model's Ops: Your Own Kernels Library](#2-changing-the-models-ops-your-own-kernels-library)

---

## 1. Prerequisites

Do these setup parts first:

- Setup part [1B (ARM toolchain and Renode)](https://github.com/ColoradoEmbeddedAI/setup/blob/main/parts/1B-arm-toolchain-and-renode.md): ARM GCC, CMake and Ninja.
- Setup part [1C (ExecuTorch)](https://github.com/ColoradoEmbeddedAI/setup/blob/main/parts/1C-executorch.md): the Python 3.12 virtual environment, the
  pinned ExecuTorch source and Python package, the shared ExecuTorch builds
  in `~/executorch/executorch-build/host` and `cortex-m4`, and the Cortex-M4
  toolchain file (step 7). This repo's `arm-none-eabi.cmake` is the same
  file; you don't need to copy it again.
- Setup part [1D (STM32F4 Discovery board)](https://github.com/ColoradoEmbeddedAI/setup/blob/main/parts/1D-stm32f4-discovery-board.md), only if you flash and debug on
  the board.

This project also runs `xxd` at configure time. On Ubuntu and WSL, install it
with `sudo apt install xxd`. On macOS it comes with the Xcode Command Line
Tools.

### Which kernels this project uses

ExecuTorch runs a model by calling one kernel per operator. A selective build
compiles only the kernels a model uses into
`libexecutorch_selected_kernels.a`. This project's model needs:

```
aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out
```

Setup 1C builds the shared `host` and `cortex-m4` trees with exactly these
ops, and `CMakePresets.json` links every ExecuTorch library, the kernels
library included, from those trees (`EXECUTORCH_BUILD_DIR`). To check that
the three ops are in your shared Cortex-M4 tree:

```bash
grep "Kernel(" ~/executorch/executorch-build/cortex-m4/executorch_selected_kernels/RegisterCodegenUnboxedKernelsEverything.cpp
```

You should see three `Kernel(` lines. If you see two (no
`_to_dim_order_copy`), your shared trees were built with an older setup op
list: redo setup part 1C, steps 6 and 7.

### Directory layout

```
~/executorch/
├── executorch/                  # ExecuTorch source (setup part 1C)
├── et-env/                      # Python virtual environment (setup part 1C)
└── executorch-build/
    ├── host/                    # shared host build (setup part 1C)
    └── cortex-m4/               # shared Cortex-M4 build (setup part 1C)
```

> **Important:** Always activate the venv before running cmake or python
> scripts: `source ~/executorch/et-env/bin/activate`
>
> CMake's configure step calls Python to run ExecuTorch's code generation
> tools (`gen_oplist`, etc.). If it finds the system Python instead of the
> venv Python, you get `ModuleNotFoundError: No module named 'executorch'`.

**`nproc` does not exist on macOS.** On macOS, replace `-j$(nproc)` in the
build commands of Section 2 with `-j$(sysctl -n hw.logicalcpu)` (plain `-j` also
works).

---

## 2. Changing the Model's Ops: Your Own Kernels Library

Only needed if you change `models/export_model.py` so that the model uses
operators other than the three above (`models/export_model.py` prints the ops
the model uses). Don't reconfigure the shared `host` and `cortex-m4` trees
with your op list: other projects use them. Instead, build a kernels library
in this project's own trees, `host-first_et` and `cortex-m4-first_et`, and
point the build at them with `ET_KERNELS_DIR`. Every other ExecuTorch library
still comes from the shared trees.

The op list is fixed when CMake configures a build tree, so a new op list
needs a new configure, not just a rebuild. If anything looks stale, delete
this project's tree (`rm -rf ~/executorch/executorch-build/cortex-m4-first_et`,
or `host-first_et`) and configure it from scratch.

### 2.1 Build the kernels library for the host

```bash
source ~/executorch/et-env/bin/activate
OPS="aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out"   # your new list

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
Cortex-M4 configure command (Section 2.2). Setup part 1C uses it only for
Cortex-M builds: a host program that registers every portable kernel
overflows the smaller table and aborts before `main()` runs.


### 2.2 Build the kernels library for the board

Use the same `OPS` as in Section 2.1 (set it again if this is a new terminal):

```bash
source ~/executorch/et-env/bin/activate
OPS="aten::mul.out,aten::add.out,dim_order_ops::_to_dim_order_copy.out"   # your new list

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

Check that your ops went in:

```bash
grep "Kernel(" ~/executorch/executorch-build/cortex-m4-first_et/executorch_selected_kernels/RegisterCodegenUnboxedKernelsEverything.cpp
```

You should see one `Kernel(` line per op. If an op is missing,
check that you used its `.out` name.

#### Flag notes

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
table to fit a tiny op list. Do **not** instead hand-edit the
`kMaxOperators` constant in `operator_registry.cpp`: that file is compiled
into every ExecuTorch build tree on the machine, and patching it breaks the
host trees the next time they are rebuilt. `MAX_KERNEL_NUM` scopes the
change to one build tree.

### 2.3 Point the project at your kernels library

Configure the project again with `ET_KERNELS_DIR` set, then build as in
[README.md](README.md):

```bash
cmake --preset host  -DET_KERNELS_DIR=$HOME/executorch/executorch-build/host-first_et
cmake --preset stm32 -DET_KERNELS_DIR=$HOME/executorch/executorch-build/cortex-m4-first_et
```

CMake remembers the value in the project's build folder. To go back to the
shared trees, delete `build/host` or `build/stm32` and configure without
`-DET_KERNELS_DIR`.
