# Sandbox profiles

The `sandbox/` folder has two profiles for macOS `sandbox-exec`. They limit what the engine and the build can do.

| Profile | Use | What it allows |
|---|---|---|
| `sandbox/server.sb` | the API server | reads of the binary, the kernels folder and one model folder; connections to the API; Metal |
| `sandbox/build.sb` | a build | everything, except the network |

`sandbox-exec` is deprecated by Apple, but it is still on macOS and it still works.

## Defaults without a sandbox

Without a profile, these are the defaults:

- The server writes no file (only `--conversations` makes it write, to the folder you name), runs no other program and
  connects to no other computer. It opens the model's files, the files beside them (see `MODEL_DIR` below) and its
  kernels. Pictures come in the request: it fetches no URL and opens no path that a request names. Its log has counts,
  sizes and speeds, and no text of a prompt or a reply.
- Two things outside the server do more. The download of a pack, which asks on a terminal first, runs `/usr/bin/curl`
  (https only) and writes to `~/.permalloy/models`. It compares the size of each file, not a checksum. The `tower` tool writes
  the output file you name.
- The server listens on 127.0.0.1 only. No option changes this address. Other computers cannot connect.

These defaults do not stop the programs on this Mac. Any local process can call the API, a process of another user
account too: there is no password. Such a process can use the model, erase a conversation from memory, and learn from the
count of cached tokens in a reply whether its prompt starts like one that the server holds. It cannot read the text of
another conversation. A web page in a browser on this Mac can also send requests to 127.0.0.1. The "Connection rules"
section of [API.md](API.md) says which of these requests the server refuses.

## Run the server in the sandbox

`server.sb` denies everything that it does not allow. It needs five parameters. Give real paths, without
symlinks, except for `KERNELS_LINK`. A sixth, `CONVERSATIONS`, is for a server with `--conversations`.

| Parameter | Value |
|---|---|
| `BINARY` | the binary, for example `out/permalloy` |
| `KERNELS` | the real path of the `kernels` folder beside the binary |
| `KERNELS_LINK` | `<the binary's folder>/kernels`. `./build.sh` makes this path a symlink to the repository's `kernels` folder. The engine opens its kernels through it. If it is a real folder, give the same path as `KERNELS`. |
| `MODEL_DIR` | one folder that holds the model shards, the vision tower (`mmproj*.gguf`), the n-gram table (`ngram/`), and, where there are any, the trained draft head (`.head`) and the file for `--weights` |
| `USER_CACHE` | the real path of the user's cache folder: `realpath "$(getconf DARWIN_USER_CACHE_DIR)"`. `getconf` gives a path under `/var`, which is a symlink to `/private/var`. With that path the profile does not match, Metal cannot build its header modules, and every kernel fails with `KernelCompileFailed`. |
| `CONVERSATIONS` | optional: the real path of the folder for `--conversations`. Make it first (`mkdir -m 700`): in the sandbox the server cannot. |

1. Build the engine with `./build.sh`.
2. Put the model files in one folder, for example `models/qwen4`.
3. Run the server:

```sh
BIN=$(realpath out/permalloy)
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

- The server can read only the binary, the kernels folder, the model folder, and the files of macOS that every process
  may read under Apple's base rules (`system.sb`): the system libraries, and others such as `/etc/passwd`. It can read
  nothing else in your home folder.
- The server can write no file. With `-D CONVERSATIONS=<folder>` it can read and write that folder, and no other.
- The server can accept connections. It cannot open a connection to any address, 127.0.0.1 included.
- The server cannot start another program. The model download (it runs `curl`) does not work in this profile.
- The profile allows the lookup of Metal's shader compiler, a system service outside the sandbox. The engine
  compiles its kernels with it when it loads. Metal gives that service access to two folders in the user's
  cache folder (`com.apple.metalfe` and `com.apple.gpuarchiver`). The server itself cannot read or write them.

A rule in a profile cannot name 127.0.0.1 alone: `localhost` in a rule means every address of this Mac. The profile
allows connections to all addresses of this Mac. The server itself binds to 127.0.0.1 only.

`python3 -I -B tests/test_sandbox.py` runs small system programs under the profile and checks these limits. It needs no
model and no GPU.

## Build in the sandbox

`build.sb` allows everything except the network. Use it to make sure that a build downloads nothing:

```sh
sandbox-exec -f sandbox/build.sb <build command>
```
