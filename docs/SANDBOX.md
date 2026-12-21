# Sandbox profiles

The `sandbox/` folder has two profiles for macOS `sandbox-exec`. They limit what the engine and the build can do.

| Profile | Use | What it allows |
|---|---|---|
| `sandbox/server.sb` | the API server | reads of the binary, the kernels folder and one model folder; connections to the API; Metal |
| `sandbox/build.sb` | a build | everything, except the network |

`sandbox-exec` is deprecated by Apple, but it is still on macOS and it still works.

## Defaults without a sandbox

Without a profile, these are the defaults:

- The engine runs the API server only. It has no mode that runs commands or writes files.
- The server listens on 127.0.0.1 only. No option changes this address. Other computers cannot connect.
- `--no-agent` is still accepted, so older scripts work. It has no effect.

These defaults do not stop the programs on this Mac. Any local process can call the API. A web page in a browser
on this Mac can also send requests to 127.0.0.1. The "Connection rules" section of [API.md](API.md) says which
of these requests the server refuses.

## Run the server in the sandbox

`server.sb` denies everything that it does not allow. It needs five parameters. Give real paths, without
symlinks, except for `KERNELS_LINK`.

| Parameter | Value |
|---|---|
| `BINARY` | the binary, for example `out/openmx` |
| `KERNELS` | the real path of the `kernels` folder beside the binary |
| `KERNELS_LINK` | `<the binary's folder>/kernels`. `./build.sh` makes this path a symlink to the repository's `kernels` folder. The engine opens its kernels through it. If it is a real folder, give the same path as `KERNELS`. |
| `MODEL_DIR` | one folder that holds the model shards, the vision tower (`mmproj*.gguf`) and the n-gram table (`ngram/`) |
| `USER_CACHE` | the real path of the user's cache folder: `realpath "$(getconf DARWIN_USER_CACHE_DIR)"`. `getconf` gives a path under `/var`, which is a symlink to `/private/var`. With that path the profile does not match, Metal cannot build its header modules, and every kernel fails with `KernelCompileFailed`. |

1. Build the engine with `./build.sh`.
2. Put the model files in one folder, for example `models/qwen4`.
3. Run the server:

```sh
BIN=$(realpath out/openmx)
MODELS=$(realpath models/qwen4)
CACHE=$(realpath "$(getconf DARWIN_USER_CACHE_DIR)")
sandbox-exec -f sandbox/server.sb \
  -D BINARY="$BIN" \
  -D KERNELS="$(realpath "$(dirname "$BIN")/kernels")" \
  -D KERNELS_LINK="$(dirname "$BIN")/kernels" \
  -D MODEL_DIR="$MODELS" -D USER_CACHE="$CACHE" \
  "$BIN" "$MODELS/<model>-00001-of-00002.gguf" --port 8080
```

In this profile:

- The server can read only the binary, the kernels folder, the model folder and the system libraries.
- The server can write no file.
- The server can accept connections. It cannot open a connection to any address, 127.0.0.1 included.
- The server cannot start another program. The model download (it runs `curl`) does not work in this profile.
- The profile allows the lookup of Metal's shader compiler, a system service outside the sandbox. The engine
  compiles its kernels with it when it loads. Metal gives that service access to two folders in the user's
  cache folder (`com.apple.metalfe` and `com.apple.gpuarchiver`). The server itself cannot read or write them.

A rule in a profile cannot name 127.0.0.1 alone: `localhost` in a rule means every address of this Mac. The profile
allows connections to all addresses of this Mac. The server itself binds to 127.0.0.1 only.

## Build in the sandbox

`build.sb` allows everything except the network. Use it to make sure that a build downloads nothing:

```sh
sandbox-exec -f sandbox/build.sb <build command>
```
