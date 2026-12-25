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
- A file in the folder of `--conversations` that is damaged or made up and makes the server read or write past its
  memory, or that the server takes up although another build, model or set of options wrote it.
- A sandbox profile that allows more than [docs/SANDBOX.md](docs/SANDBOX.md) says.

## Not in scope

- Use of the API by programs and other accounts on the same Mac. The server has no password.
- A server that you make reachable from other computers, through a proxy or a tunnel.
- What the model writes. Do not run its tool calls without a check of your own.
- Problems of macOS, Metal or ImageIO themselves. Report those to Apple.

## Conversations on disk

The server writes conversations to disk only with `--conversations DIR`
([README](README.md#keep-conversations-across-restarts)). The files are not encrypted. They have the rights 0600 in a
folder that the server makes with 0700. A folder that exists keeps its rights. It is refused if it is another account's, if
its mode lets others write to it, or if its access control list allows anybody anything. FileVault protects the files while
the Mac is off.

`POST /slots/N/erase` deletes the slot's file. A deleted file can stay in backups and snapshots of the disk. A file that
the server does not take up, for example one of an older build, stays in the folder until its slot has a new
conversation to save, or until you delete it.

The server checks a file before it uses it: owner, rights and access control list, no link, its length, every count, id
and place in it, and a checksum of every piece. The checksum finds damage. It is not a signature: a program that runs as you can write a file
that passes, with a conversation or numbers of its choice. Such numbers can make the replies of that conversation wrong.
Treat them as you treat the numbers of a model file.

## Model files

Load model files only from sources that you trust. The product build does not check array bounds as it runs. For a file you
are not sure of, build with `ZIG_MODE=ReleaseSafe ./build.sh` and use the sandbox profile.
