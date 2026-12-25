# Security

## Report a problem

Use GitHub's private reports: the "Security" tab of this repository, then "Report a vulnerability". Do not open a public
issue for it. Say which commit and which macOS version you use, and how to make the problem happen. A small file or request
that shows it helps most. There is no promised time for an answer. Only the latest commit of the main branch gets fixes.

## In scope

- A web page in a browser that gets past the server's connection rules ([docs/API.md](docs/API.md)).
- A request that makes the server read or write memory it should not, or open a file or an address.
- A damaged or made-up model file (GGUF, mmproj, `.head`, `.proj`, `.owt`) that makes the program read or write past its
  memory.
- A sandbox profile that allows more than [docs/SANDBOX.md](docs/SANDBOX.md) says.

## Not in scope

- Use of the API by programs and other accounts on the same Mac. The server has no password.
- A server that you make reachable from other computers, through a proxy or a tunnel.
- What the model writes. Do not run its tool calls without a check of your own.
- Problems of macOS, Metal or ImageIO themselves. Report those to Apple.

Load model files only from sources that you trust. The product build does not check array bounds as it runs. For a file you
are not sure of, build with `ZIG_MODE=ReleaseSafe ./build.sh` and use the sandbox profile.
