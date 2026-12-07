# NeuroBrix build of the Apple GPU (Metal) backend for Triton

[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/NeuroBrix)

This is the NeuroBrix build of the Apple GPU backend for Triton: the backend the [NeuroBrix](https://github.com/NeuroBrix/neurobrix)
engine runs on macOS, built, tested, measured and shipped by the NeuroBrix project. It is not an official Triton distribution.

**Maintainer:** Hocine Benkelaya ([benkelaya](https://github.com/benkelaya)), for the NeuroBrix project
([github.com/NeuroBrix/neurobrix](https://github.com/NeuroBrix/neurobrix), [neurobrix.org](https://neurobrix.org)).

It is based on the Apple GPU backend proposed upstream in
[triton-lang/triton-ext#126](https://github.com/triton-lang/triton-ext/pull/126). Branch `nbx/apple` carries our fix on top:

- a chained `tt.addptr` keeps an i64 offset 64-bit, [triton-lang/triton-ext#181](https://github.com/triton-lang/triton-ext/issues/181),
  sent upstream as [imperatormk/triton-ext#32](https://github.com/imperatormk/triton-ext/pull/32).

Issues we found and reported upstream while running the backend across the NeuroBrix catalogue:
[#130](https://github.com/triton-lang/triton-ext/issues/130) (a pointer loaded from a tensor reads zeros),
[#147](https://github.com/triton-lang/triton-ext/issues/147) (a polled flag never sees another program's store in the same launch),
[#156](https://github.com/triton-lang/triton-ext/issues/156) (autoreleased buffer references outside any pool),
[#181](https://github.com/triton-lang/triton-ext/issues/181) (the i64 offset above).

We send our fixes upstream.

**Install:** `python -m nbxtensor install-metal` installs the wheels below into the active environment.

**Wheels:** the releases of this repository carry two macOS arm64 wheels, `triton` 3.8.0 built with `TRITON_EXT_ENABLED=1`
(Triton's own MIT licence inside) and the backend packaged as `nbx-triton-apple`, each with its sha256 in the release notes.

**Covered for now:** Python 3.12 only, macOS 15 or later on Apple silicon (arm64). Tested on macOS 27 with an M4 Pro.

**Licence:** unchanged. MIT Expat, as in this repository's [LICENSE](LICENSE), with the Kernelize and Meta copyrights kept. The
`backend/AppleGPU` directory carries no licence file of its own, so the repository's MIT licence covers it.

---

# Triton Extensions

<a href="https://github.com/triton-lang/triton-ext/actions?query=workflow%3ACI">
   <!-- markdownlint-disable MD013 -->
   <img src="https://github.com/triton-lang/triton-ext/workflows/CI/badge.svg" alt="build status" />
</a>
<a href="https://discord.com/channels/1189498204333543425/1483539998702567587">
   <img src="https://img.shields.io/badge/discord-join_chat-blue.svg" alt="discord chat" />
    <!-- markdownlint-enable MD013 -->
</a>

A collection of out-of-tree extensions for the Triton compiler, including
passes, dialects, backends, and language extensions.

> NOTE: this project is *under construction*. It is currently in the early
> stages of development and parts of it will likely change. Contributions are
> welcome but be aware that the foundations may change rapidly.

## Overview

This repository provides a framework for developing Triton compiler extensions
that extend Triton without modifying the upstream codebase. Extensions are built
as shared libraries that are dynamically loaded by Triton at runtime. Extensions
are distributed as Python wheels.

The upstream infrastructure is documented:

- [upstream][triton-plugins].
- in [slides][slides-jan-2026] from the January 2026 Triton Community Meetup
- in more [slides][slides-jul-2026] from the July 2026 Triton Community Meetup.

### Structure

Extensions live in subdirectories, each built as a separate Triton wheel:

- **[`backend/`](./backend/)**: For new Triton backends (e.g., a new device
  target).

- **[`dialect/`](./dialect/)**: For adding MLIR dialects to Triton.

- **[`pass/`](./pass/)**: For adding MLIR passes to Triton (e.g.,
  [`arithmetic-intensity`][arithmetic-intensity]).

- **[`extensions/`](./extensions/)**: For extensions that bundle dialects,
  passes, and language bindings together (e.g., [`utlx`][utlx]).

- **[`support/`](./support/)**: Contains infrastructure code to automatically
  register extensions with Triton.

## Prerequisites

- C++ compiler with C++20 support
- CMake
- GitHub CLI ([`gh`]), for downloading pre-built dependencies (optional)
- Ninja
- Python 3, for tests and build scripts; install dependencies with
  `pip install -r requirements.txt`
- Triton, built with `TRITON_EXT_ENABLED=ON`, see
  [`download_triton_wheel.py`][download_triton]. Note: Extensions are enabled by
  default in Triton releases 3.7 and beyond.
- LLVM compilation artifacts, see [`download_llvm.py`][download_llvm]

## Build

This extension repository is designed to be built out-of-tree. It expects to be
pointed to both LLVM compilation artifacts and an installed Triton wheel. List
available extensions with [`list_extensions.py`][list_extensions].

To build the extensions:

1. **Build LLVM**, one of the following ways:

   - *download pre-built*: run [`download_llvm.py`][download_llvm], optionally
     specifying a specific upstream build.
   - *build locally*: run something like the upstream
     [`build-llvm-project.sh`][build_llvm] and set `LLVM_INSTALL_DIR` in the
     environment.

1. **Build Triton**, one of the following ways:

   - *download pre-built*: run [`download_triton_wheel.py`][download_triton],
     optionally with a specific `<version>+git<commit>` pattern, and
     `pip install triton-*.whl`. To list available wheels, run
     [`ci/list_triton_wheels.py`][list_triton].
   - *build locally*: run `TRITON_EXT_ENABLED=1 python setup.py bdist_wheel` in
     the Triton source tree, then `pip install triton-*.whl` here. To use a
     non-installed version, set `TRITON_WHEEL_DIR` in the environment.

1. **Build extensions**:

   ```bash
   make build
   ```

   Optionally set `LLVM_INSTALL_DIR` and `TRITON_WHEEL_DIR` to custom locations;
   by default triton-ext will helpfully [search] for them in the project
   directory.

A sample build might look like:

```bash
python -m venv --prompt triton-ext .venv
source .venv/bin/activate
pip install -r requirements.txt

ci/download_triton_wheel.py
pip install triton-*.whl
ci/download_llvm.py

make build
```

## Test

Run the test suite to verify the extensions are working correctly:

```bash
make test
```

## Use

Extensions are loaded by Triton by their `__init__.py` file (see
`libtriton.extend_with(...))`:

```bash
pip install <extension>.whl
python your_script.py
```

And in your script:

```python
import triton
import triton-<extension>
...
```

## Support NeuroBrix

NeuroBrix is open source and built in the open. If it saves you time or runs your models on the GPU you already own, you can help it grow through [GitHub Sponsors](https://github.com/sponsors/NeuroBrix).
Questions about supporting the project: contact@neurobrix.org

[arithmetic-intensity]: ./pass/ArithmeticIntensity/
[build_llvm]: https://github.com/triton-lang/triton/blob/main/scripts/build-llvm-project.sh
[download_llvm]: ./ci/download_llvm.py
[download_triton]: ./ci/download_triton_wheel.py
[list_extensions]: ./ci/list_extensions.py
[list_triton]: ./ci/list_triton_wheels.py
[search]: ./ci/pick_local_artifact.py
[slides-jan-2026]: https://docs.google.com/presentation/d/1dnm8uhvabdwqsQAsaPM7IRpEh2tktQ91E1d40r91n1M
[slides-jul-2026]: https://docs.google.com/presentation/d/1QwuwCZbhwUnFKA9VSxR0Lww0guwnmJtt6TvdUkMQooE
[triton-plugins]: https://github.com/triton-lang/triton/tree/main/examples/plugins
[utlx]: ./extensions/utlx/
[`gh`]: https://cli.github.com/
