# Release checklist

Do these steps before a public release, from the root of a clean checkout of the commit that you will release. Write the
result of each in the release record. Do not go on while one fails.

## 1. History

What is in the commits goes public with them, and only a rewrite of the history changes it after the first push.
`e1a6e36` is the last commit of upstream; the project's own come after it.

1. One author, with a no-reply address, and one time zone, UTC:

   ```sh
   git log --format='%an <%ae> | %cn <%ce>' e1a6e36..HEAD | sort | uniq -c
   git log --format='%ad %cd' --date=format:%z e1a6e36..HEAD | tr ' ' '\n' | sort | uniq -c
   ```

2. The messages describe the change and nothing private. Read each line that this prints:

   ```sh
   git log --format='%h %s%n%b' e1a6e36..HEAD | grep -n -i -E 'private|recording|transcript|chats|co-authored-by|generated with'
   ```

3. No path of a home folder in any version of a file:

   ```sh
   git log -p e1a6e36..HEAD | grep -n -E '^\+.*(/Users/|/home/)'
   ```

4. `v0.1.0` and `v0.1.1` are upstream's tags. Do not publish them as releases of openmx.

## 2. Tree

1. No home path, and no text in another language but for test strings and tables. Read each line:

   ```sh
   git grep -n -I -E '/Users/|/home/' HEAD -- . ':!docs/RELEASE.md'
   git grep -n -I -P '[^\x00-\x7F]' HEAD -- '*.md' '*.zig' '*.py' '*.sh' '*.sb' '*.metal' '*.h'
   ```

2. No build output, model file or local setting. The fixtures of the tests are small and belong there:

   ```sh
   git ls-files | grep -v '^tests/fixtures/' | grep -E '\.(gguf|owt|head|proj|safetensors|bin|log)$|^out/|\.zig-cache|__pycache__|\.env'
   ```

3. The name of the upstream engine stands only where the text credits it:

   ```sh
   git grep -n -i -w mote HEAD -- . ':!NOTICE' ':!LICENSE'
   ```

## 3. Licences

1. `LICENSE` keeps upstream's copyright line, `LICENSE-APACHE-2.0` is there, and `NOTICE` names upstream at `e1a6e36`.
2. Each project that a source comment names as the origin of code is in `NOTICE`:

   ```sh
   git grep -n -i -E 'ported|adapted|lifted|taken by way|values from|after (mlx|llama)' HEAD -- src kernels
   ```

3. `docs/MODELS.md` states no more about the model's licence than the model card.

## 4. Build and test

1. `./build.sh check` ends with `check: all N steps passed`. It uses the GPU.
2. The product build knows no bench setting. This prints `0`:

   ```sh
   strings out/openmx | grep -c -E 'OPENMX_(LENIENT|TILE|ROWS|SCREEN)'
   ```

3. The tests that need the model pass ([TESTING.md](TESTING.md#tests-that-need-the-model)).

## 5. Numbers

1. Measure with the product build and no `OPENMX_*` variable set, 5 runs or more:

   ```sh
   python3 -I bench/bench.py --url http://127.0.0.1:8080 --runs 5 --out release.json
   ```

2. Read the memory footprint and the load time in the same session.
3. Put these numbers in the README with the Mac, the macOS version, the model files, the optional files and the options.
   Delete the rows that you did not measure again, or leave them with their date.
4. Each number in the documents has a source: a run in the record, a file's size, or a value in the code.

## 6. A cold start

In a new user account, follow [BUILD.md](BUILD.md), the README's quick start and [MODELS.md](MODELS.md) word for word. Send
one chat request and one with a picture. Each gap that you find is a fix to the page.

## Open when this page was written (2026-12-24)

- One Mac was measured. The oldest macOS that works is not known, and no GPU without matrix units has run the kernels
  ([HARDWARE.md](HARDWARE.md)).
- `tests/vision.py` fails on one of its five pictures, the one of 1700 x 1100: 3 of its 1,802 rows have a cosine of 0.971
  to 0.987 to the reference's, under the test's 0.99 (2026-12-25). The build of 2026-12-23 gives the same values. Half
  precision alone does not explain it: the reference with its linear steps rounded so keeps these rows above 0.9998.
- The Q8_0 n-gram table, which the engine prefers and the downloader fetches, was not measured.
- No OpenAI client library was run against the server ([API.md](API.md#using-openai-client-libraries)).
- The files that make the `fast` profile faster are not published, and `screen.proj` has no documented way to make its input.
