# Building from source

`build.sh` builds the engine and runs its tests with a Zig that is already on your Mac.
The script never downloads anything.

## Requirements

- An Apple Silicon Mac. The engine runs on Metal; other systems are not supported.
- Zig 0.17.1 exactly. The script checks the version and stops if it is different.
- The Xcode Command Line Tools, for the system frameworks and the linker: `xcode-select --install`. Xcode itself is not
  needed.
- Python 3 for `check` and `check-cpu` only. The one that comes with the Command Line Tools is enough.

## Install Zig

1. Get Zig 0.17.1 for `aarch64-macos` (54 MB) from the official download page, https://ziglang.org/download/:

   ```sh
   curl -fLO https://ziglang.org/download/0.17.1/zig-aarch64-macos-0.17.1.tar.xz
   ```

2. Compare its SHA-256 sum with the one on that page:

   ```sh
   shasum -a 256 zig-aarch64-macos-0.17.1.tar.xz
   ```

3. Unpack it, and put its folder on the `PATH` of this terminal window:

   ```sh
   tar -xf zig-aarch64-macos-0.17.1.tar.xz
   export PATH="$PWD/zig-aarch64-macos-0.17.1:$PATH"
   ```

4. Run `zig version`. It must print `0.17.1`.

A Zig from a package manager works too, as long as it is this version. It moves on to the next version when the package
manager does, and the script then stops.

If a different Zig comes first on your `PATH`, give the script the path to 0.17.1:

```sh
ZIG=/path/to/zig-0.17.1/zig ./build.sh
```

## Targets

| Command | What it does | Output |
|---|---|---|
| `./build.sh` | Product build (`src/main.zig`). It runs the `fast` profile unless `--profile exact` is given. | `out/permalloy` |
| `./build.sh bench` | Bench build, which reads the `PERMALLOY_*` settings from the environment (`src/bench.zig`) | `out/permalloy-bench` |
| `./build.sh test [word...]` | Unit tests (see [TESTING.md](TESTING.md)): all, or those whose names hold one of the words. No model, no GPU. | `out/tests-bench`, `out/tests-product` |
| `./build.sh kernels` | Kernel tests (`tests/quants.zig`). They run on the GPU with synthetic weights. No model. | none |
| `./build.sh check` | Runs `build`, `bench`, `test` and `kernels`, then every `bench/test_*.py` and `tests/test_*.py`. Every step runs even after one fails. The last line is `check: all N steps passed` or `check: FAILED: <steps>`, and the exit status is 1 on a failure. It uses the GPU (see [TESTING.md](TESTING.md)). | `out/permalloy`, `out/permalloy-bench` |
| `./build.sh check-cpu` | `check` without `kernels`: it does not use the GPU. | the same |
| `./build.sh clean` | Removes `out/` and `.zig-cache/` | none |
| `./build.sh help` | Shows the list of targets | none |

Both builds use `-O ReleaseFast`, which checks no array bound and no integer overflow. With `ZIG_MODE=ReleaseSafe` in
the environment both check them as they run: a fault then ends the program with a message, instead of reading or writing
memory that is not its own. Its cost in speed is not measured. The unit tests always use `-O ReleaseSafe`.

## Where the files go

- The binaries go to `out/`.
- The binary loads its Metal kernels at run time from a `kernels` folder beside it. It knows the sum of every kernel
  source it was built with (`src/kernel_sums.txt`, which the script writes before each build and Git ignores) and does
  not start with another one; the bench build prints a warning and goes on.
  The script makes `out/kernels` a link to the `kernels` folder of the repository.
  If you move the binary, copy or link `kernels` next to it.
- All Zig caches go to `.zig-cache/` in the repository, not to your home folder.
  `./build.sh clean` removes them.

Git ignores `out/` and `.zig-cache/`.

## Errors

| Message | Cause | Fix |
|---|---|---|
| `Zig 0.17.1 not found` | No `zig` on `PATH`, or `ZIG` points to a missing file | Install Zig 0.17.1, or set `ZIG` |
| `Zig 0.17.1 is required; ... is X` | A different Zig version | Install 0.17.1, or set `ZIG` to it |
| `this engine builds only on an Apple Silicon Mac` | Not macOS on arm64 | Build on an Apple Silicon Mac |
| `KernelCompileFailed`, when the engine starts | The Metal of this macOS does not take a kernel; the lines above it hold the compiler's message | See [HARDWARE.md](HARDWARE.md) |
| `kernel source ... is not the one that this program was built with` | The `kernels` folder beside the binary is from another build | Copy the binary and the `kernels` folder of the same build together |
