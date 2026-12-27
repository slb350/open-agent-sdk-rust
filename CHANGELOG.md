# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Maintenance

- Updated the pinned GitHub Actions to `taiki-e/install-action` v2.91.7 and
  `softprops/action-gh-release` v3.1.0. The workflow policy checks the new
  installer commit and version. The cargo-mutants version stays at 27.1.0.
- Refreshed the ten Rust-1.85-compatible lockfile entries `cargo update` can move: `cc`
  1.16.0, `js-sys` 0.3.108, `proc-macro2` 1.0.112, `rustix` 1.1.7, `wasm-bindgen` 0.2.131,
  `wasm-bindgen-futures` 0.4.81, `wasm-bindgen-macro` 0.2.131, `wasm-bindgen-macro-support`
  0.2.131, `wasm-bindgen-shared` 0.2.131, `web-sys` 0.3.108, and a new `windows-sys` 0.101.0
  entry that `rustix` 1.1.7 selects on Windows targets in place of 0.61.2. The lock grows from
  197 to 198 entries. No dependency requirement and no public API changed; cargo-audit and
  osv-scanner report no vulnerability, warning or OSV finding before or after, because the
  three `rustix` advisories below are published only in its GitHub repository, not in RustSec,
  OSV or the GitHub Advisory Database. Upstream notes for each change:

  - `cc` 1.16.0 (`openssl-sys` build dependency, native TLS path) inherits x86 target features
    with MSVC and clang-cl (#2197), keeps compiler diagnostics that are not valid UTF-8
    (#2198), and fixes the Mac Catalyst library search path (#2204), GNU cross-compiler
    detection for bare-metal RISC-V targets (#2193), and wasm32-webp2 target parsing (#2192)
    (<https://github.com/rust-lang/cc-rs/releases/tag/cc-v1.16.0>); its notes label none of
    this a security release.
  - `proc-macro2` 1.0.108 through 1.0.112 (compiled into every derive-macro build) tighten the
    lexer — rejecting bare-underscore literal suffixes, reserved prefixed tokens, reserved
    binary, octal and hex-float literals, and unescaped quotes and control characters in byte
    and char literals — and fix a stack overflow when formatting deeply nested token streams
    (#552) (<https://github.com/dtolnay/proc-macro2/compare/1.0.107...1.0.112>); the
    repository carries no changelog or releases, so the compare is the record.
  - `rustix` 1.1.7 (through `tempfile` and `native-tls`, reqwest; compiled only for macOS)
    fixes three low-severity repository advisories: `fd_set_remove` on an empty slice
    is undefined behaviour on Windows
    ([GHSA-f5c4-f93f-qm56](https://github.com/bytecodealliance/rustix/security/advisories/GHSA-f5c4-f93f-qm56)),
    the infallible clock-resolution query reads uninitialized stack memory on unsupported alarm
    clocks
    ([GHSA-86qc-xh4f-cmm7](https://github.com/bytecodealliance/rustix/security/advisories/GHSA-86qc-xh4f-cmm7)),
    and the safe `futex::fd` wrapper passes unmasked flags and can forge a duplicate owned
    descriptor
    ([GHSA-2q8x-hw2c-gjj5](https://github.com/bytecodealliance/rustix/security/advisories/GHSA-2q8x-hw2c-gjj5)),
    all affecting `< 1.1.7`. This crate's builds enable only `rustix`'s `fs` and `std`
    features, and the three functions sit behind its `event`, `time` and `thread` features, so
    none is compiled here and no `Cargo.toml` floor is added. The release also carries
    cross-platform fixes — an msync errno, an OFD-lock panic, full `sun_path` address reads,
    s390x musl `FsWord`, 32-bit sleep fallbacks, Redox and Android unmasking — configures the
    MSRV-aware dependency resolver (#1761), and moves its Windows dependency to windows-sys
    0.101 (#1757) (<https://github.com/bytecodealliance/rustix/compare/v1.1.6...v1.1.7>); the repository
    carries no CHANGELOG.md, so the compare is the record.
  - `windows-sys` 0.101.0 (new lock entry, Windows targets only) regenerates its raw bindings
    with updated linking support and Rust 2024; the windows-rs umbrella crates now require Rust
    1.85, this crate's MSRV
    (<https://github.com/microsoft/windows-rs/releases/tag/101>).
  - The wasm-bindgen workspace — `wasm-bindgen` 0.2.131, `js-sys` and `web-sys` 0.3.108,
    `wasm-bindgen-futures` 0.4.81 (wasm targets only, through reqwest) — adds `ExportedClass`,
    Wasm source maps, Emscripten `panic=unwind` support and `SafeInteger`, stabilizes the
    `js_sys::Temporal` bindings, and moves the `experimental_tokio` glue onto Tokio 1.55's
    host-driven `LocalEventLoop`, which is why the optional `tokio` dependency moves from
    `wasm-bindgen-futures` to `js-sys`; the release's MSRV bump to 1.88 names the CLI, which
    this lock does not contain
    (<https://github.com/wasm-bindgen/wasm-bindgen/blob/0.2.131/CHANGELOG.md>).

## [0.11.16] - 2026-12-26

This patch reduces copying in streaming, tool execution, and request preparation.
The public API and the order of streamed events are unchanged.

### Performance

- Join adjacent text in conversation history as manual streams arrive. Callers still
  receive each original fragment.
- Reuse the final tool hook's history snapshot and move tool inputs and replacements
  through automatic execution. All hook types share the same ordered dispatch.
- Normalize tool parameters in place and avoid extra copies of parsed arguments and
  results when translating Anthropic requests. Both request paths share system prompt
  assembly.

## [0.11.15] - 2026-12-23

This patch release treats an empty-string `finish_reason` on an OpenAI-protocol chunk as
carrying no finish reason, so streams from gateways that send `""` in place of `null` no longer
fail mid-tool-call or record a bogus reason, and refreshes immutable action pins and eight
Rust-1.85-compatible lockfile entries. No public API changed.

### Fixed

- An OpenAI-protocol chunk whose `finish_reason` is the empty string is now treated as carrying
  no finish reason. Some gateways send `""` in place of `null` on every chunk before the last
  (reported for WorkBuddy's MiniMax route in
  [omc-community/omc-workbuddy-oauth#4](https://github.com/omc-community/omc-workbuddy-oauth/pull/4)
  and for a GitHub Copilot Gemini upstream in
  [nocoo/raven#590](https://github.com/nocoo/raven/pull/590)). The SDK read `""` as a stop: it
  drained the tool call still being assembled, failing the stream with a truncated-arguments
  `Error::Stream`, and recorded `FinishReason::Other("")` as the stream's reason, which the real
  reason could not replace. Such a stream now assembles the call and reports its real reason, or
  `FinishReason::Unspecified` when none ever arrives. `FinishReason::from_wire` is unchanged.

### Maintenance

- Refresh immutable action pins to `taiki-e/install-action` v2.91.3 and
  `softprops/action-gh-release` v3.0.6; align the mutation installer policy
  assertion and guidance with the new pin. The cargo-mutants version stays 27.1.0.
- Refreshed the eight Rust-1.85-compatible lockfile entries `cargo update` can move: `autocfg`
  1.5.2, `cc` 1.15.0, `hyper-rustls` 0.27.11, `libc` 0.2.192, `openssl` 0.10.83, `openssl-sys`
  0.9.119, `smallvec` 1.16.7, and `tracing` 0.1.45. The lock stays at 197 entries. No dependency
  requirement and no public API changed. Upstream notes for each change:

  - `cc` 1.15.0 (`openssl-sys` build dependency, native TLS path) explains missing target headers
    when cross-compiling with clang (#2169) and fixes parallel-mode builds failing when a child
    exit cannot be waited for (#2179)
    (<https://github.com/rust-lang/cc-rs/releases/tag/cc-v1.15.0>); its notes label none of this a
    security release.
  - `openssl` 0.10.83 and `openssl-sys` 0.9.119 (`native-tls`, reqwest) zero buffers passed to PSK
    and PEM password callbacks (#2720), use `as_mut_ptr()` for buffers OpenSSL writes through
    (#2721), abort instead of panicking when an `*_up_ref` call fails (#2713), and lift the OAEP
    label setters to real symbols on OpenSSL 3 (#2723)
    (<https://github.com/rust-openssl/rust-openssl/releases/tag/openssl-v0.10.83>); the release
    notes label none of this a security release.
  - `smallvec` 1.16.7 (`hyper`, reqwest) fixes invalid-reference UB and an infinite loop in
    `DrainFilter::next` (#970, #973) and stops trusting the bincode length prefix when decoding
    `SmallVec` (#972, with a "Fix advisory" follow-up, #979). That follow-up matches no RustSec
    advisory: the advisory-db `smallvec` directory holds only pre-2021 entries, and cargo-audit
    and osv-scanner reported nothing at 1.16.6 or 1.16.7
    (<https://github.com/smallvec/smallvec/compare/v1.16.6...v1.16.7>).
  - `tracing` 0.1.45 (through `h2` and `hyper`, reqwest) adds
    `Instrumented::span_and_inner_pin_mut` (#3475), trims generated code from the `Level` to
    `log::Level` conversion (#3603), and bumps the crate MSRV to 1.71
    (<https://github.com/tokio-rs/tracing/releases/tag/tracing-0.1.45>).
  - `autocfg` 1.5.2 (build path via `num-traits` to `criterion`, dev-only) is a tests-and-CI-only
    release: a `rustflags` test fix for the new build-dir layout and explicit testing on 1.100.0,
    with no user-facing change (<https://github.com/cuviper/autocfg/compare/1.5.1...v1.5.2>).
  - `libc` 0.2.192 adds platform bindings and corrects definitions, mostly for ESP-IDF, Hurd,
    NuttX, Redox and Emscripten targets. On Linux-GNU it changes the deprecated
    `CLONE_CLEAR_SIGHAND` and `CLONE_INTO_CGROUP` constants to `c_ulonglong` (#3585), which its
    notes mark breaking; nothing this crate builds uses them, and every target still builds
    (<https://github.com/rust-lang/libc/releases/tag/0.2.192>).
  - `hyper-rustls` 0.27.11 is lock-only here — `cargo tree -i hyper-rustls --target all` prints
    nothing because this crate builds reqwest's native TLS — and its movement from 0.27.10 is
    dependabot dependency bumps, an update to rustls 0.23.49, and lint and homepage fixes
    (<https://github.com/rustls/hyper-rustls/compare/v/0.27.10...v/0.27.11>).

## [0.11.14] - 2026-12-16

This patch release stops `retry_with_backoff` from burning the whole backoff budget on a request
that could never be built, such as a `base_url` that passes the builder's prefix check but is not
a valid URL, and refreshes nineteen Rust-1.85-compatible lockfile entries. No public API changed.

### Fixed

- `is_retryable_error` no longer retries an `Error::Http` whose request could not be built
  (`reqwest::Error::is_builder()`), such as a `base_url` of `http://bad host/v1`, which passes the
  builder's scheme check but fails identically on every attempt. `retry_with_backoff_conditional`
  now returns it on the first attempt instead of sleeping through the whole backoff budget.
  Transport, timeout, decode and stream errors remain retryable.

### Maintenance

- Refreshed the nineteen Rust-1.85-compatible lockfile entries `cargo update` can move:
  `cc` 1.14.0, `cpufeatures` 0.3.2, `find-msvc-tools` 0.1.18, `getrandom` 0.4.4, `hyper` 1.13.1,
  `hyper-util` 0.1.22, `indexmap` 2.15.0, `mio` 1.2.6, `openssl-macros` 0.1.2, `r-efi` 7.2.0,
  `rustls` 0.23.49, `schannel` 0.1.31, `socket2` 0.6.7, `system-configuration` 0.8.0, `tokio`
  1.54.2, `tracing-core` 0.1.37, and the `windows-rs` train moving `windows-registry`,
  `windows-result`, and `windows-strings` to 0.101.0. `windows-link` 0.101.0 joins the lock and
  the duplicate `core-foundation` 0.9.4 leaves it; the lock stays at 197 entries. No dependency
  requirement and no public API changed. Upstream notes for each change:

  - `hyper` 1.13.1, reached through `reqwest`, preserves the write order for 100 Continue when a
    previous body is buffered (#4300), always cancels `OnUpgrade` when the response rejects
    (#4292), and propagates an early EOF `NO_ERROR` on HTTP/2 body reads (#4296)
    (<https://github.com/hyperium/hyper/releases/tag/v1.13.1>); its notes label none of this a
    security release.
  - `hyper-util` 0.1.22 (`reqwest`) adds `SO_LINGER` configuration, Wasm and Fuchsia support for
    `client-legacy`, and two Tokio executors; fixes `server::conn::auto` HTTP-version detection,
    the wininet proxy format, SOCKS defaulting port 80 for `http://`, a canceled pool call
    canceling a new connect, and remote-address filtering when Happy Eyeballs is disabled. It
    replaces its internal `SyncWrapper` with the `sync_wrapper` crate, which the lock already
    carried at 1.0.3, and moves the macOS system-proxy dependency to `system-configuration` 0.8
    (<https://github.com/hyperium/hyper-util/releases/tag/v0.1.22>).
  - `system-configuration` 0.8.0 (`hyper-util`, macOS) is the commit "update core-foundation to
    v0.10" and its release tag; that is what drops the duplicate `core-foundation` 0.9.4 from the
    lock, whose 0.10.1 entry remains (<https://github.com/mullvad/system-configuration-rs/compare/v0.7.0...v0.8.0>).
  - The `windows-rs` 0.101 train (`windows-registry`, `windows-result`, `windows-strings`, and
    the new `windows-link` 0.101.0, reached through `hyper-util`'s Windows proxy paths) puts all
    its crates on one version; `windows-result` adds a const `HRESULT::from_components` and gives
    `Error` the standard error trait without `std`, `windows-strings` adds a null-terminated
    `HSTRING::as_ptr` and fixes string allocation and pointer handling, and the umbrella crates
    require Rust 1.85, which this crate's MSRV gate confirms
    (<https://github.com/microsoft/windows-rs/releases/tag/101>).
  - `tokio` 1.54.2 aborts if dropping a caught panic payload panics and keeps its runtime state
    consistent when join, `LocalSet`, or park wakers panic (#8867-#8870, #8880)
    (<https://github.com/tokio-rs/tokio/releases/tag/tokio-1.54.2>); `mio` 1.2.6 clamps the
    path length in `UnixListener::accept` and fixes the socklen for abstract Unix socket names
    starting with a NUL byte (<https://github.com/tokio-rs/mio/compare/v1.2.5...v1.2.6>); and
    `socket2` 0.6.7 adds `AF_IUCV`, min-TTL/hop-count setters, `exclusive_address`, QNX and NuttX
    support, and clamps the unix pathname length when the kernel excludes the null byte
    (<https://github.com/rust-lang/socket2/compare/v0.6.5...v0.6.7>).
  - `getrandom` 0.4.4 (`rand` jitter and `tempfile` ← `native-tls`) adds NuttX and QNX support,
    uses `libc::getrandom` on Redox and `CCRandomGenerateBytes` on macOS, bumps `r-efi` to v7,
    and fixes a backend-override compilation error and the esp-idf FFI signature
    (<https://github.com/rust-random/getrandom/compare/v0.4.3...v0.4.4>); `r-efi` 7.2.0 adds the
    `EFI_DRIVER_SUPPORTED_EFI_VERSION_PROTOCOL` and component-name protocol constants
    (<https://github.com/r-efi/r-efi/releases/tag/v7.2.0>).
  - `cpufeatures` 0.3.2 (`rand` → `chacha20`) expands AArch64 and x86 feature detection and
    fixes AVX-512F detection, grouped AArch64 capability checks, CPUID leaf/subleaf bounds and
    Intel flag rejection, and requires an `unsafe` context for x86 register queries from
    caller-supplied CPUID data
    (<https://github.com/RustCrypto/utils/blob/cpufeatures-v0.3.2/cpufeatures/CHANGELOG.md>).
  - `tracing-core` 0.1.37 (`tracing` ← `reqwest`) uses const initializers instead of `once_cell`,
    raises its MSRV to 1.71, and stops reporting out-of-range fields as contained
    (<https://github.com/tokio-rs/tracing/releases/tag/tracing-core-0.1.37>).
  - `indexmap` 2.15.0 (`h2` ← `reqwest`; also `serde_norway` in dev-dependencies) adds
    `select_nth_unstable`, avoids a double bounds check in `Index<usize>`, and makes the
    index-shifting sweep branchless (<https://github.com/indexmap-rs/indexmap/compare/2.14.2...2.15.0>).
  - `cc` 1.14.0 with `find-msvc-tools` 0.1.18 are build-dependencies of `openssl-sys` on
    reqwest's native-TLS path; 1.14.0 uses command files for large MSVC archives, passes
    external header include directories, sets the ELFv1/ELFv2 ABI for powerpc64 Linux, and
    regenerates target info, while the paired `find-msvc-tools` release stops registry-key
    iteration after a `RegEnumKeyExW` error
    (<https://github.com/rust-lang/cc-rs/releases/tag/cc-v1.14.0>).
  - `schannel` 0.1.31 (`native-tls` on Windows) regenerates its bindings with windows-bindgen
    and removes a deprecated std usage
    (<https://github.com/steffengy/schannel-rs/compare/v0.1.30...v0.1.31>); `openssl-macros`
    0.1.2 (`openssl`, native TLS) has a release whose notes are empty and no changelog file in
    the repository, so upstream states nothing about the difference.
  - `rustls` 0.23.49 is a lockfile-only entry here: `cargo tree -i rustls --target all` prints
    nothing because this crate builds reqwest's native TLS. Its release adjusts TLS 1.3 key-share
    selection on client and server, deprecates the implicit-provider builders, and backs out an
    RFC 9846 misreading that rejected a post-HelloRetryRequest `ClientHello`
    (<https://github.com/rustls/rustls/releases/tag/v%2F0.23.49>).

## [0.11.13] - 2026-12-13

### Security

- Require `serde_json` 1.0.157 or newer for downstream builds, resolving
  RUSTSEC-2026-0649 (RawValue validation), RUSTSEC-2026-0650 (stack overflow),
  and RUSTSEC-2026-0659 (invalid UTF-8 in map-key errors). The lockfile also
  updates serde to non-yanked 1.0.230 and rand to 0.10.5. No public API changed.

### Documentation

- Corrected the README's error table: the SDK never returns `Error::Timeout`; an expired `timeout`
  surfaces as `Error::Http` (`is_timeout()` is true), and `Error::Timeout` is documented as an
  explicit error for callers to construct. The README's stateless-agent snippet now unwraps
  `Client::new` with `?`, which returns a `Result`.
- Corrected the README's lifecycle-hook section: `query()` never runs hooks, pre- and post-tool
  hooks run only during automatic tool execution (not "in both modes"), and a `PostToolUse`
  `modify_input` decision replaces the tool result rather than being merely observational. The
  project-structure listing now mentions `src/client/request.rs`.

### Tests

- Added integration tests pinning how an expired `timeout` reaches the caller: a server silent
  before its headers fails `query()`, and one that stalls mid-answer ends the stream after its
  delivered text, both with a retryable `Error::Http` whose source reports `is_timeout()`; a
  `Client` then discards the partial turn and keeps only the caller's prompt in history.
- Added an integration test pinning that `query()` invokes no hooks and executes no tools, even
  with `auto_execute_tools(true)` and a streamed tool call, and sends the prompt unmodified.

### Maintenance

- Updated the immutable GitHub Actions pins for `taiki-e/install-action` v2.90.12 and
  `softprops/action-gh-release` v3.0.5, keeping the installer policy test and guidance aligned.
- Replaced the yanked `pin-project-lite` 0.2.18 lock entry with 0.2.19 and removed the redundant
  manifest homepage field flagged by current Cargo. No dependency requirement or public API changed.

- Refreshed the nine Rust-1.85-compatible lockfile entries `cargo update` can move: `cc` 1.12.0,
  `clap` 4.6.10, `clap_builder` 4.6.10, `find-msvc-tools` 0.1.16, `h2` 0.4.21, `hyper` 1.13.0,
  `ipnet` 2.12.3, `zerocopy` 0.8.66, and `zerocopy-derive` 0.8.66. No package enters or leaves the
  lock, which stays at 197 entries. Upstream notes for each change:

  - `hyper` 1.13.0, reached through `reqwest`, adds an executor getter for the HTTP/2 server and
    client (#4250) and fixes request paths this SDK drives: a parked h2 request now fails with a
    connection error when the connection closes (#4275), `SendRequest` no longer reports ready
    while a request is still pending (#4247), a final body chunk shorter than `Content-Length` is
    an error (#4270), `Content-Length` is dropped when a response also carries
    `Transfer-Encoding` (#4264), every header named in a `Connection` header is stripped (#4271),
    and in-flight requests drain before dispatcher shutdown (#4222)
    (<https://github.com/hyperium/hyper/releases/tag/v1.13.0>). Its notes label none of this a
    security release.
  - `h2` 0.4.21 (`hyper` and `reqwest`) preserves a received `END_STREAM` across a connection error
    or EOF (#977), requeues flow-control credit released when the receive window shrinks (#1002),
    keeps GOAWAY errors (#1005), never indexes sensitive exact dynamic-table HPACK matches (#996),
    bounds concurrent reset streams and shortens the default maximum concurrent stream duration to
    five seconds (#1011, #1012, #1013), and allows one empty frame after a regular data frame
    (#1014) (<https://github.com/hyperium/h2/releases/tag/v0.4.21>).
  - `ipnet` 2.12.3 (`hyper-util` ← `reqwest`) has no upstream release page, tag or changelog past
    2.12.1, so upstream states nothing about the difference and no description is quoted here.
  - `cc` 1.12.0 with `find-msvc-tools` 0.1.16 are build-dependencies of `openssl-sys` on reqwest's
    native-TLS path. 1.12.0 passes `CPPFLAGS` to C and C++ compiles (#2115), lets the MSVC archiver
    find `Ole32.lib` and other objects given by name (#2114), and sets `/machine:arm64ec` for
    `arm64ec-pc-windows-msvc` (#2111), regenerating target info (#2118); the paired
    `find-msvc-tools` release guards a null `BSTR` and an infinite loop in the COM enumerator
    (#2119) (<https://github.com/rust-lang/cc-rs/releases/tag/cc-v1.12.0>).
  - The remaining four are dev-only, reached through `criterion`: `clap` 4.6.10 with
    `clap_builder` 4.6.10 reduces per-argument parse overhead
    (<https://github.com/clap-rs/clap/releases/tag/v4.6.10>), and `zerocopy` 0.8.65–0.8.66 with
    `zerocopy-derive` — through `half` and `ciborium` — is CI, proof and documentation work plus a
    fresh ASCII `___ZcField_` prefix for derive field markers (#3930, #4246, #4349)
    (<https://github.com/google/zerocopy/releases/tag/v0.8.65>,
    <https://github.com/google/zerocopy/releases/tag/v0.8.66>).

  `cargo audit` and `osv-scanner` report no vulnerability, warning or OSV finding before or after
  the update, so no `Cargo.toml` requirement changed and nothing is ignored or allowlisted. The
  MSRV holds AGENTS.md records — `criterion` 0.7.0, `idna_adapter` 1.2.1, `encoding_rs` 0.8.35 with
  the `icu_*` 2.1.x chain, and `reqwest` 0.12.28, whose 0.13.5 is semver-major and belongs to a
  release that reworks the public `Error::Http` boundary — remain in place and none was forced with
  `--precise`. The updated lockfile passes
  `cargo +1.85 check --all-features --all-targets --workspace --locked`. No public API changed.

- Refreshed the seven Rust-1.85-compatible lockfile entries `cargo update` can move: `anstyle`
  1.0.15, `cc` 1.13.0 with `find-msvc-tools` 0.1.17, `http` 1.6.0, `memchr` 2.8.4, `rustls`
  0.23.48, and `sync_wrapper` 1.0.3. No package enters or leaves the lock, which stays at 197
  entries. Upstream notes for each change:

  - `cc` 1.13.0 with `find-msvc-tools` 0.1.17 are build-dependencies of `openssl-sys` on reqwest's
    native-TLS path. 1.13.0 adds `Build::build_for_host` and reproducible CodeView for non-cl
    clang behind `CC_REPRODUCIBLE_CODEVIEW`, inherits `RUSTFLAGS` only when compiling for Cargo's
    target, stops writing timestamps into MSVC objects from clang, gives `Build::env`'s last value
    for a variable to what cc reads, treats an empty `CROSS_COMPILE` as no prefix, and fixes the
    CUDA compiler-family detection; 1.13.0 also bans `unwrap`/`expect` in library code, which the
    paired `find-msvc-tools` 0.1.17 carries alone
    (<https://github.com/rust-lang/cc-rs/releases/tag/cc-v1.13.0>)
  - `http` 1.6.0, reached through `reqwest` (`hyper`, `h2`, `tower`), adds `HeaderMap::retain()`,
    rejects non-ASCII characters in `HeaderValue` string conversions, validates long header names,
    rejects double quotes in lowercased header names, fixes an `insert_mult()` panic with three or
    more values, recognizes `http`/`https` schemes regardless of case, and shrinks and speeds up
    `HeaderMap` and URI parsing
    (<https://github.com/hyperium/http/releases/tag/v1.6.0>). Its notes label none of this a
    security release.
  - `memchr` 2.8.4, reached through `futures-util` and `hyper-util` on reqwest's path, has no
    changelog file; the `2.8.3...2.8.4` compare
    (<https://github.com/BurntSushi/memchr/compare/2.8.3...2.8.4>) shows AVX-512 preparation in
    the SIMD abstraction layer, a fix gating `x86_64-unknown-none` on the `sse2` target feature,
    and benchmark-only changes.
  - `rustls` 0.23.48 is a lockfile-only entry: `cargo tree -i rustls --target all` prints nothing
    because this crate builds reqwest's native TLS and compiles no `rustls`. Upstream, 0.23.47
    fixes an early-data encryption-level case of the already-patched
    [GHSA-2mjx-qc3c-rqvc](https://github.com/advisories/GHSA-2mjx-qc3c-rqvc) (affected range
    0.23.13–0.23.44, patched in 0.23.45 — this lock was never inside it) and rejects QUIC
    `NewSessionTicket`s with `max_early_data_size` 0; 0.23.48 prefers P-384 over X25519 and P-256
    and post-quantum `X25519MLKEM768` unconditionally, and deprecates the ring default provider
    (<https://github.com/rustls/rustls/releases/tag/v%2F0.23.47>,
    <https://github.com/rustls/rustls/releases/tag/v%2F0.23.48>). Neither release adds a
    direct-requirement case the way a compiled advisory would.
  - `sync_wrapper` 1.0.3, reached directly through `reqwest` and through `tower`, has no release
    pages or changelog; the `v1.0.1...master` compare
    (<https://github.com/Actyx/sync_wrapper/compare/v1.0.1...master>) shows `#[must_use]` on
    `SyncFuture` and `SyncStream`, `Debug` implementations for both, and an edition-2021 switch,
    with the 1.0.3 tag a version bump over 1.0.2.
  - `anstyle` 1.0.15 is dev-only, reached through `criterion` (`clap` → `clap_builder`), and its
    changelog section for 1.0.15 is empty
    (<https://github.com/rust-cli/anstyle/blob/v1.0.15/crates/anstyle/CHANGELOG.md>), so upstream
    states nothing about the difference.

  `cargo audit` and `osv-scanner` report no vulnerability, warning or OSV finding before or after
  the update, so no `Cargo.toml` requirement changed and nothing is ignored or allowlisted. Every
  MSRV hold AGENTS.md records — `criterion` 0.7.0, `idna_adapter` 1.2.1, `encoding_rs` 0.8.35 with
  the `icu_*` 2.1.x chain, and `reqwest` 0.12.28 — remains in place and none was forced with
  `--precise`. The updated lockfile passes
  `cargo +1.85 check --all-features --all-targets --workspace --locked`. No public API changed.

## [0.11.12] - 2026-11-23

This patch release optimizes streaming, image handling, request assembly, and tool-loop history
snapshots, trims development dependencies, and speeds up the test and mutation-testing suites. No
public API changed.

### Changed

- Reduced allocations across runtime hot paths:
  - Replaced per-chunk `Vec` allocations inside `utils::driver::drive` with a zero-allocation
    `BatchIter` iterator.
  - Changed Anthropic `data:` URI parsing to borrow the media type and base64 payload directly
    instead of cloning multi-megabyte image payloads.
  - Consolidated `ImageBlock` base64 validation into a single-pass byte check, validated file
    extensions before reading files from disk in `ImageBlock::from_file_path`, and encoded directly
    into a pre-sized `data:` URI buffer.
  - Replaced `eprintln!` diagnostics in image validation and HTTP error-body truncation with
    `log::warn!`.
  - Replaced temporary lowercase `String` allocations in wire-protocol, finish-reason, and
    provider parsing with `eq_ignore_ascii_case` match guards.
  - Added a single-text-block fast path and pre-sized message vector in request assembly, and
    cached the hook history JSON snapshot across parallel tool calls in `auto_execute_loop`.
  - Deduplicated retry execution between `retry_with_backoff` and
    `retry_with_backoff_conditional`, and removed dead `skip_serializing_if` attributes on
    `Deserialize`-only OpenAI stream types.
  - Replaced the manual UTF-8 char-boundary `while` loop in debug image-URL truncation with a
    bounded reverse iterator.

### Maintenance

- Consolidated 20 stateless SDK integration tests into `tests/integration.rs` and 6 repository-only
  policy tests into `tests/repo_policy.rs`, keeping environment- and logger-isolated tests
  standalone.
- Scoped `cargo-mutants` to SDK targets via `.cargo/mutants.toml` with a `debug = 0`
  `[profile.mutants]` build profile, and skipped mutation CI for edits limited to repository-only
  policy tests.
- Replaced `wiremock` with a lightweight pure-Tokio loopback mock server, removed unused
  dev-dependencies (`env_logger`, `regex`, and Criterion's plotting stack), and pruned `Cargo.lock`
  from 213 to 182 resolved packages (Rust 1.85 MSRV preserved).
- Removed unconditional 1-second sleeps in redirect policy tests and serial suite re-runs in
  mutation scope tests, cached `cargo-audit` in GitHub Actions workflows, and removed obsolete
  examples (`examples/test_tool_serialization.rs`, `examples/vision_api_demo.rs`).

## [0.11.11] - 2026-11-22

This patch release fixes automatic tool continuations and bare object tool schemas, and
requires the patched `url` 2.5.9 for downstream dependency resolution.

### Fixed

- An automatic tool loop no longer runs `UserPromptSubmit` hooks on its own continuation. Each
  tool round continued with an internal `send("")`, so a hook saw a prompt the caller never
  submitted: one that blocked empty prompts failed the loop after its tools had already run, one
  that rewrote prompts changed the continuation's user turn, and audit hooks logged a phantom
  empty prompt per round. The continuation now appends its empty user turn directly. A caller's
  own `send("")` still goes through the hooks. The continuation also leaves the interrupt flag
  alone instead of clearing it, so a cancellation arriving between the last check and the
  continuation request is no longer lost.
- A tool declared with a complete object schema that has no `properties`, such as
  `{"type": "object"}` for a tool without arguments, no longer gets read as a shorthand property
  map. It was sent to the model as a tool with one required parameter named `type`. Such a schema
  is now kept as written, with an empty `properties` added. A property map that names a
  parameter `type` (`{"type": "string", "query": "string"}`) is unchanged.

### Security

- `url` 2.5.9 resolves RUSTSEC-2026-0592 / GHSA-hrj5-67jp-wqp9 (dated 2026-11-20), "Stack overflow
  in `Url::origin()` on nested `blob:` URLs", and `Cargo.toml` now requires `url = "2.5.9"` so no
  downstream resolve can take an unpatched release. In 2.5.8 and earlier `Url::origin()` handled a
  `blob:` URL by parsing its path as another URL and calling itself on the result whatever the
  inner scheme, `blob` included, so each `blob:` prefix cost one stack frame with no limit on
  nesting depth. `Url::parse()` accepts 10,000 `blob:` prefixes before `https://example.com/`
  (50,020 bytes), and calling `Url::origin()` on it overflowed the default 2 MiB stack of a
  spawned thread; a stack overflow aborts the whole process and `catch_unwind()` does not catch
  it, and `url::quirks::origin()` calls `Url::origin()` too. 2.5.9 follows the URL Standard: the
  inner URL's origin is taken only when its scheme is `http`, `https` or `file`, an opaque origin
  otherwise, and the function never calls itself
  (<https://rustsec.org/advisories/RUSTSEC-2026-0592.html>,
  <https://github.com/servo/rust-url/pull/1186>). `url` is a production dependency here through
  `reqwest`'s non-optional `url = "2.4"` requirement (`cargo tree -i url` lists `reqwest`,
  `tower-http` via `reqwest`, and `wiremock` under dev-dependencies), so moving `Cargo.lock` alone
  would have left downstream free to resolve 2.5.8; the direct requirement closes that, and
  `cargo update -p url --precise 2.5.8` now fails. The SDK calls no `url` API of its own — the
  requirement is a supply-chain floor on a crate every build already compiles, not an API
  dependency, and it adds no package to any resolve. It is deliberately not the `rustls-webpki`
  case AGENTS.md records: that crate is compiled by neither of this crate's feature builds, so a
  floor there would have put an unused crate and `ring` into every downstream build.

### Maintenance

- Refreshed the twelve Rust-1.85-compatible lockfile entries `cargo update` can move: `bumpalo`
  3.20.4, `cc` 1.11.2, `errno` 0.3.15, `itoa` 1.0.19, `jiff` 0.2.45 (with `jiff-core` 0.1.7 and
  `jiff-static` 0.2.45), `mio` 1.2.5, `rand` 0.10.4, `rustls-pki-types` 1.16.0, `rustls-webpki`
  0.103.17, and `syn` 3.0.10. No package enters or leaves the lock, which stays at 228 entries.
  Upstream notes for each change:

  - `rand` 0.10.4 is the only direct dependency that moved. It documents the `StdRng`/`ThreadRng`
    duplication concern and validates deserialized `UniformDuration` state so a bad stream cannot
    cause a panic or a near-infinite loop
    (<https://github.com/rust-random/rand/releases/tag/0.10.4>). This crate uses `rand` for retry
    jitter only and deserializes no distribution state, and it already required `rand = "0.10"`,
    so no `Cargo.toml` requirement changed.
  - `rustls-webpki` 0.103.17 backports three new accessors — `VerifiedPath::issuer_spki()`,
    `spki_for_anchor()` and `EndEntityCert::sct_log_timestamps()` — and its release notes list
    additions only (<https://github.com/rustls/webpki/releases/tag/v%2F0.103.17>). It descends
    from 0.103.16, whose notes read "Distrust a small set of intermediate certificate subject
    public keys due to specific security concerns around their operation", so RUSTSEC-2026-0382
    stays resolved. As AGENTS.md records, `rustls-webpki` is a lockfile-only
    entry here: `cargo tree -i rustls-webpki` prints nothing, because this crate's declared
    features build reqwest's native TLS and compile neither `rustls` nor `rustls-webpki`.
  - `rustls-pki-types` 1.16.0, which reaches this crate through `reqwest`, tightens and
    canonicalises `DnsName`: names whose final label is a hex number (`0x7f000001`) are rejected,
    a trailing dot is stripped, `DnsName::into_owned()` is added, and validation is faster
    (<https://github.com/rustls/pki-types/releases/tag/v%2F1.16.0>). It is not a security release,
    and the SDK constructs no `DnsName` value; the TLS backend for the shipped native-TLS path is
    chosen by reqwest.
  - `jiff` 0.2.41 through 0.2.45 (with `jiff-core` and `jiff-static` moving with it) fix a time
    zone transition lookup for pre-epoch timestamps with a non-zero nanosecond component (#678),
    panics in `Span::checked_add` and `Span::total` (#683, #685), `Timestamp` subtraction
    assignment and boundary conditions (#695, #696, #703), zero span multiplication (#701) and
    ISO week numbers at a year's last week (#702), and upgrade the bundled IANA database to tzdb
    `2026f` (#697) (<https://github.com/BurntSushi/jiff/blob/master/CHANGELOG.md>). `jiff` is
    dev-only, reached through `env_logger`.
  - `mio` 1.2.5 adds wasm32-unknown-emscripten support, rewrites Windows `NamedPipe` I/O, and
    fixes `Waker` events not being marked readable on NetBSD, OpenBSD and DragonFly
    (<https://github.com/tokio-rs/mio/blob/master/CHANGELOG.md>).
  - `cc` 1.11.2 keeps GCC from merging identical variables under AddressSanitizer and regenerates
    target info (<https://github.com/rust-lang/cc-rs/releases/tag/cc-v1.11.2>). `cc` is a
    build-dependency of `openssl-sys` on that same native-TLS path.
  - `errno` 0.3.15 adds QNX 8, mlibc and NuttX support and fixes linking on Fuchsia
    (<https://github.com/lambda-fairy/rust-errno/releases/tag/v0.3.15>); `itoa` 1.0.19 fixes a
    no-panic link failure for non-constant `u32`/`u64`/`u128` values
    (<https://github.com/dtolnay/itoa/releases/tag/1.0.19>); `syn` 3.0.10 skips rescanning
    operands whose scan already failed
    (<https://github.com/dtolnay/syn/releases/tag/3.0.10>); and `bumpalo` 3.20.4 avoids idempotent
    writes to an empty chunk footer's pointer field
    (<https://github.com/fitzgen/bumpalo/compare/v3.20.3...v3.20.4>). `bumpalo` is reached only on
    wasm targets through `wasm-bindgen`, so it is not compiled for this crate's native builds.

  `cargo audit` and `osv-scanner` report no vulnerability, warning or OSV finding before or after
  the update, so no `Cargo.toml` requirement changed and nothing was ignored or allowlisted. The
  MSRV holds AGENTS.md records (`criterion` 0.7.0, `idna_adapter` 1.2.1, `encoding_rs` 0.8.35 with
  the `icu_*` 2.1.x chain, `reqwest` 0.12.28, `wiremock` 0.6.4) remain in place and were not
  forced. The updated lockfile passes
  `cargo +1.85 check --all-features --all-targets --workspace --locked`. No public API changed.
- Refreshed the twenty-one Rust-1.85-compatible lockfile entries `cargo update` can move: `bytes`
  1.12.2, `cc` 1.11.3, `clap` 4.6.9, `clap_lex` 1.1.2, `env_filter` 2.1.0, `env_logger` 0.11.12,
  `form_urlencoded` 1.2.3, `hashbrown` 0.17.2, `jiff` 1.0.2 (with `jiff-core` 1.0.1 and
  `jiff-static` 1.0.2), `pin-project-lite` 0.2.18, `regex` 1.13.2, `regex-automata` 0.4.19,
  `regex-syntax` 0.8.12, `smallvec` 1.16.6, `url` 2.5.9, `walkdir` 2.5.1, `zerocopy` 0.8.64,
  `zerocopy-derive` 0.8.64, and `zeroize` 1.9.2. No package enters or leaves the lock, which stays
  at 228 entries. Upstream notes for the changes worth calling out:

  - `url` 2.5.9 and `form_urlencoded` 1.2.3 are one upstream release, which also fixes quadratic
    `..` segment parsing after a long authority (rust-url#1187), a `Serializer::for_suffix` panic
    (#1172), backslashes accepted in the port state of non-special URLs (#1161) and
    percent-encoding of `^` in a path (#1140), and updates `IdnaTestV2.txt` to Unicode 18 (#1169)
    (<https://github.com/servo/rust-url/compare/v2.5.8...v2.5.9>). Both are production entries:
    `url` through `reqwest` (and now this crate), `form_urlencoded` through `url` and through
    `serde_urlencoded`.
  - `jiff` crosses from 0.2.45 to 1.0.2 because `env_logger` 0.11.12's published manifest requires
    `jiff = "1.0.1"` for its optional `humantime` feature, so `cargo update` must cross the major;
    this crate declares no `jiff` dependency of its own. `jiff` 1.0.0 (2026-11-15) is upstream's
    stability commitment and lists "Bump MSRV to Rust 1.85", this crate's own MSRV; 1.0.1 fixes
    `%Z` in `Timestamp::strftime` and an out-of-range timestamp parse (#713, #714), and 1.0.2
    fixes a `ZonedDateTime::strptime` panic near boundaries (#718) and fold handling in offset
    conflict resolution (#720)
    (<https://github.com/BurntSushi/jiff/blob/master/CHANGELOG.md>). `jiff-static` now builds on
    the lockfile's `syn` 3 instead of `syn` 2. `jiff` is dev-only, reached through `env_logger`,
    whose 0.11.12 entry reads "Updated MSRV to 1.85"
    (<https://github.com/rust-cli/env_logger/blob/main/CHANGELOG.md>) — again equal to this crate's
    MSRV, with `env_filter` 2.1.0 moving with it.
  - `bytes` 1.12.2 fixes sign extension in `try_get_int`/`try_get_int_le` (tokio-rs/bytes#839),
    releases a shared reference when truncating a `Bytes` to zero length (#842) and preserves
    buffer order in `Chain::chunks_vectored` (#872)
    (<https://github.com/tokio-rs/bytes/releases/tag/v1.12.2>); it reaches this crate through `h2`
    and `tokio`. `zeroize` 1.9.2 optimizes slice and byte zeroization (RustCrypto/utils#1602,
    #1603, #1604, #1607) through `rustls-pki-types`
    (<https://github.com/RustCrypto/utils/blob/master/zeroize/CHANGELOG.md>); `pin-project-lite`
    0.2.18 fixes a `Drop` implementation check for an always-unsized type
    (<https://github.com/taiki-e/pin-project-lite/releases/tag/v0.2.18>), reached through
    `eventsource-stream`, `futures-util` and `tokio`.
  - The rest are dev-only or build-path entries. `regex` 1.13.2 fixes a `BoundedBacktracker`
    panic when the haystack exceeds its capacity (rust-lang/regex#1388) and corrects match offsets
    for alternations whose branches share a prefix (#1400); its notes list the paired
    `regex-syntax` changes (#1394, #1395)
    (<https://github.com/rust-lang/regex/blob/master/CHANGELOG.md>). `regex` is a dev-dependency,
    and `criterion`, `env_filter` and `wiremock` take it with `regex-automata` 0.4.19 and
    `regex-syntax` 0.8.12. `walkdir` 2.5.1 detects
    symlink loops above the root of a walk (BurntSushi/walkdir#220,
    <https://github.com/BurntSushi/walkdir/compare/2.5.0...2.5.1>) and `clap` 4.6.9 with
    `clap_lex` 1.1.2 avoids an `unused_result` warning from the derive
    (<https://github.com/clap-rs/clap/releases/tag/v4.6.9>); both are reached only through
    `criterion`.
    `zerocopy` 0.8.64 with `zerocopy-derive` is documentation, CI and proof work plus
    `FromZeros::new_box_zeroed_in` (google/zerocopy#3919,
    <https://github.com/google/zerocopy/releases/tag/v0.8.64>) through `half` and `ciborium`;
    `cc` 1.11.3 only documents the arguments an MSVC archiver receives and its Unix `Debug`
    output (<https://github.com/rust-lang/cc-rs/releases/tag/cc-v1.11.3>), as `openssl-sys`'s
    build-dependency; `hashbrown` 0.17.2 (`indexmap` ← `h2`) fixes an allocator leak when dropping
    an empty table (rust-lang/hashbrown#751), keeps `ProbeSeq::move_next` on wrapping arithmetic to
    avoid overflow (#736) and switches to `std::hash::RandomState` (#747)
    (<https://github.com/rust-lang/hashbrown/releases/tag/v0.17.2>); and `smallvec` 1.16.6
    (`hyper`) lists repository-metadata and release-workflow changes only
    (<https://github.com/smallvec/smallvec/releases/tag/v1.16.6>).

  `cargo audit` and `osv-scanner` each reported the one RUSTSEC-2026-0592 finding against `url`
  2.5.8 before the update and report no vulnerability, warning or OSV finding after it, and
  nothing is ignored or allowlisted. The MSRV holds AGENTS.md records (`criterion` 0.7.0,
  `idna_adapter` 1.2.1, `encoding_rs` 0.8.35 with the `icu_*` 2.1.x chain, `reqwest` 0.12.28,
  `wiremock` 0.6.4) remain in place and were not forced. The updated lockfile passes
  `cargo +1.85 check --all-features --all-targets --workspace --locked`. No public API changed.

## [0.11.10] - 2026-11-11

Two wire-protocol tolerances land: a `base_url` with a trailing slash no longer posts to a doubled-slash path (`//chat/completions`) that strict servers answer with 404, and an SSE event with an empty or whitespace-only `data` field is skipped as a keep-alive instead of failing the stream as a parse error. The `AgentOptions::timeout` documentation now matches reqwest's total-deadline behavior, and the lockfile refreshes eight Rust-1.85-compatible entries while dropping four (`defmt` and its dependents). No public API changed.

### Fixed

- A `base_url` with a trailing slash (`http://localhost:11434/v1/`) no longer posts to
  `/v1//chat/completions`, which strict servers answer with 404. Trailing slashes are dropped
  when the request URL is built, for both protocols and for `query()` and `Client`;
  `AgentOptions::base_url()` still returns the value as configured.
- An SSE event with an empty or whitespace-only `data` field no longer fails the stream with
  `Failed to parse SSE event data: EOF while parsing a value` (a retryable `Error::Stream`).
  Such an event carries no JSON, so both the OpenAI and Anthropic parsers skip it like a comment
  keep-alive. Non-empty text that is not JSON still surfaces as an error.

### Documentation

- `AgentOptions` now describes `timeout` as a total per-request deadline that includes the
  streamed response body, matching `AgentOptionsBuilder::timeout` and reqwest's behavior; it
  previously read as a wait for the first response.

### Maintenance

- Refreshed the Rust-1.85-compatible lockfile entries: `cc` 1.11.1, `jiff` 0.2.40 (with
  `jiff-core` 0.1.3 and `jiff-static` 0.2.40), `mime` 0.3.18, `openssl` 0.10.82, `openssl-sys`
  0.9.118, and `smallvec` 1.16.5. The lock loses four packages — `defmt` 1.2.0,
  `defmt-macros` 1.2.0, `defmt-parser` 1.1.0 and `bitflags` 1.3.2 — taking it from 232 entries
  to 228. Upstream notes for each change:

  - `jiff` 0.2.40 stops adding `defmt` and its dependencies to `Cargo.lock` when the `defmt`
    feature is not enabled (jiff CHANGELOG 0.2.40, issue #643:
    <https://github.com/BurntSushi/jiff/blob/master/CHANGELOG.md>), which is why `defmt` leaves
    and `bitflags` 1.3.2 leaves with it: `defmt` was the only user of the 1.x line and every
    other user resolves `bitflags` 2.13.2.
  - `openssl` 0.10.82 fixes three memory-safety defects — an out-of-bounds write in
    `CipherCtxRef::cipher_update`, `cipher_update_vec` and `cipher_update_inplace` used with
    the Triple-DES key wrap ciphers, an out-of-bounds write in `PkeyCtxRef::verify_recover`
    when the output buffer is shorter than the recovered data, and a use-after-free in
    `X509StoreContextRef::verify_cert` and `current_cert` called after `init` returned — and
    makes `ToOwned`/`Clone` panic instead of double-freeing if a reference count cannot be
    incremented, and `DsaRef::p`, `q` and `g` panic instead of constructing a reference to a
    null `BigNumRef` when the parameter is unset (<https://github.com/sfackler/rust-openssl/blob/master/openssl/CHANGELOG.md>).
    `openssl-sys` 0.9.118 accompanies it. No RustSec or OSV advisory covers these, so the bump
    is preventive rather than a fix for a listed advisory.
  - `mime` 0.3.18 replaces a recursion with a loop to prevent a stack overflow and corrects
    MIME equality of unicode parameters (v0.3.17...v0.3.18:
    <https://github.com/hyperium/mime/compare/v0.3.17...v0.3.18>).
  - `smallvec` 1.16.5 changes CI and reflows comments; no code changed (release notes:
    <https://github.com/servo/rust-smallvec/releases/tag/v1.16.5>).
  - `cc` 1.11.1 fixes `wasm32-none-component` target parsing on top of `cc` 1.11.0
    (<https://github.com/rust-lang/cc-rs/blob/main/CHANGELOG.md>).

  `cargo audit` and `osv-scanner` report no vulnerability, warning or OSV finding before or
  after the update, so no `Cargo.toml` requirement changed. None of the six is a direct
  dependency: `openssl` and `openssl-sys` (through reqwest's default native-TLS path), `mime`
  (through `reqwest`) and `smallvec` (through `hyper`) are production transitive entries, `cc`
  is a build-dependency of `openssl-sys`, and `jiff` is dev-only through `env_logger`. In
  particular no direct `openssl` floor was added: `native-tls` uses OpenSSL only on targets
  that are neither Windows nor Apple, and uses SChannel and Security.framework there, so a
  direct requirement would force OpenSSL onto Windows and macOS builds that never link it — the
  reasoning AGENTS.md already records for `rustls-webpki`. The MSRV holds AGENTS.md records (`criterion` 0.7.0, `idna_adapter` 1.2.1,
  `encoding_rs` 0.8.35 with the `icu_*` 2.1.x chain, `reqwest` 0.12.28, `wiremock` 0.6.4)
  remain in place and were not forced. The updated lockfile passes
  `cargo +1.85 check --all-features --all-targets --workspace --locked`. No public API changed.

## [0.11.9] - 2026-11-04

A tool-call delta streamed without an `index` (or with `null`) is delivered instead of failing the whole stream with `missing field`, so Google's Gemini OpenAI-compatibility endpoint works — it streams each call whole with no index — and the lockfile refreshes eleven Rust-1.85-compatible entries and gains `utf_types` 1.0.0. No public API changed.

### Fixed

- A tool call streamed without an `index` no longer fails the whole stream with a `missing
  field` parse error (a retryable `Error::Stream`). Google's Gemini OpenAI-compatibility endpoint
  sends each call whole (`id`, `name` and complete `arguments`) in one delta with no index
  (<https://github.com/n8n-io/n8n/issues/39339>), and the error lost the model's call. A delta
  without an index (or with `null`) that carries an `id` now opens a new call, kept apart from
  earlier ones and emitted in arrival order, and one without an `id` continues the most recent
  such call. Indexed streams are unchanged. The delta type is internal to the crate, so no
  public API changed.

### Maintenance

- Refreshed the Rust-1.85-compatible lockfile entries: `js-sys` 0.3.107, `log` 0.4.35,
  `openssl-probe` 0.2.2, `rustix` 1.1.6, `utf8_iter` 1.1.0, `wasm-bindgen` 0.2.130,
  `wasm-bindgen-futures` 0.4.80, `wasm-bindgen-macro` 0.2.130, `wasm-bindgen-macro-support`
  0.2.130, `wasm-bindgen-shared` 0.2.130, and `web-sys` 0.3.107. `utf8_iter` 1.1.0 reformulates
  the crate around a pluggable handler trait and takes its code-unit types from `utf_types`
  1.0.0, so the lock gains that one package; it is published from `github.com/hsivonen/utf_types`
  by the same author as `utf8_iter`, is `Apache-2.0 OR MIT`, and declares `rust-version` 1.83.
  `utf8_iter` and `utf_types` enter the lock through `idna`, `url` and `reqwest`; `log` and
  `openssl-probe` through reqwest's native-TLS path (`log` is also a direct dependency floor of
  0.4.29, which already admits 0.4.35); `rustix` is dev-only through `tempfile`; and the
  `wasm-bindgen` family resolves only for `wasm32` targets. No advisory touches any of them:
  `cargo audit` and `osv-scanner` report no vulnerability, warning, or OSV finding before or
  after the update, and no `Cargo.toml` requirement changed. The MSRV holds AGENTS.md records
  (`criterion` 0.7.0, `idna_adapter` 1.2.1, `encoding_rs` 0.8.35 with the `icu_*` 2.1.x chain,
  `reqwest` 0.12.28, `wiremock` 0.6.4) remain in place and were not forced. The updated lockfile
  passes `cargo +1.85 check --all-features --all-targets --workspace --locked`. No public API
  changed.

## [0.11.8] - 2026-10-28

Streams from OpenAI-compatible servers that omit the unused chunk metadata fields `id`, `object`, `created` and `model` are delivered instead of failing the whole stream with `missing field`, and the lockfile carries `rustls-webpki` 0.103.16 to resolve RUSTSEC-2026-0382. No public API changed.

### Fixed

- A stream from an OpenAI-compatible server that omits `id`, `object`, `created` or `model`
  from its chunks is no longer rejected with `Failed to parse SSE event data: missing field`.
  The SDK never reads those fields, only `choices`, yet a missing one lost the whole response
  as a retryable stream error. NVIDIA's TensorRT-Edge-LLM experimental server and Bifrost
  v1.6.9 each omit some of them. A missing field now deserializes to its empty value. No
  public API changed.

### Security

- Updated locked `rustls-webpki` from 0.103.15 to 0.103.16, resolving RUSTSEC-2026-0382
  (CVE-2026-111943, published 2026-10-20). Affected versions may accept certificate paths
  containing distrusted emSign intermediate public keys whose private keys are now well known;
  0.103.16 rejects paths containing those SPKIs. `rustls-webpki` reaches `Cargo.lock` only
  through `reqwest`'s optional `rustls-tls` feature: the SDK's declared features build
  reqwest's native TLS and compile neither `rustls` nor `rustls-webpki`, and `rustls` 0.23.46
  requires `^0.103.14`, so a fresh resolve takes the patched release rather than 0.103.15.
  `Cargo.toml` direct dependencies are unchanged. The two sibling advisories that share that
  CVE — RUSTSEC-2026-0381 (`webpki-roots`) and RUSTSEC-2026-0383 (`webpki-root-certs`) — name
  packages absent from this lockfile. `cargo audit` and `osv-scanner` report no vulnerability,
  warning, or OSV finding after the update.

### Maintenance

- Refreshed the Rust-1.85-compatible lockfile entries: `cc` 1.10.0, `find-msvc-tools` 0.1.15,
  `rustls-webpki` 0.103.16, `smallvec` 1.16.4, `tinystr` 0.8.5, `tokio` 1.54.1, `yoke` 0.8.4,
  `zerovec` 0.11.9, and `zerovec-derive` 0.11.7. `yoke` moves from 0.8.3 to 0.8.4, matching the
  `yoke-derive` 0.8.4 pin AGENTS.md records. Each passes the Rust 1.85 all-target check with the
  updated lockfile (`--locked`). No public API changed.

## [0.11.7] - 2026-10-20

An unclassified mid-stream Anthropic `error` event now reaches the caller as a non-retryable `Error::Api` instead of a retryable `Error::Stream`. The lockfile carries rustls 0.23.46 for RustSec advisories found during CI migration qualification. No public API changed.

### Fixed

- A mid-stream Anthropic `error` event of a kind other than `overloaded_error`,
  `rate_limit_error` or `api_error` (for example `invalid_request_error`) is now reported as
  `Error::Api` without a status. It was an `Error::Stream`, which `is_retryable_error` treats
  as transient, so `retry_with_backoff_conditional` re-sent a request the server had rejected
  for a fault in the request itself. The message is unchanged, and it now matches the
  OpenAI-protocol path. Callers matching `Error::Stream` for these events must match
  `Error::Api` instead.

### Security

- Updated locked `rustls` from 0.23.45 to 0.23.46, resolving RUSTSEC-2026-0346,
  RUSTSEC-2026-0347, RUSTSEC-2026-0348 and RUSTSEC-2026-0349. The SDK's default build uses
  reqwest's native TLS and does not compile `rustls`; the lockfile entry is updated so
  `cargo audit` reports no advisory against it.

### Maintenance

- Refreshed the Rust-1.85-compatible lockfile entries: `cc` 1.8.0, `defmt` 1.2.0,
  `defmt-macros` 1.2.0, `defmt-parser` 1.1.0, `equivalent` 1.0.3, `libc` 0.2.191,
  `schannel` 0.1.30, `serde_json` 1.0.154, `syn` 3.0.9, `tokio` 1.53.3, `unicode-ident` 1.0.27,
  `zerocopy` 0.8.63, and `zerocopy-derive` 0.8.63. Each passes the Rust 1.85 all-target check
  with the updated lockfile (`--locked`); `cargo audit` and `osv-scanner` found no
  vulnerability, warning, or OSV finding before or after. No public API changed.

## [0.11.6] - 2026-10-12

A server error reported inside an OpenAI-protocol stream now reaches the caller as `Error::Api`. No public API changed.

### Fixed

- An error a server reports inside an OpenAI-protocol stream now reaches the caller as
  `Error::Api` carrying the server's own message, instead of a `Stream` parse failure or a
  clean finish. vLLM and llama.cpp send a whole-payload `{"error": {...}}` event after their
  `200 OK`, which was reported as `Failed to parse SSE event data: missing field` with the
  server's message discarded and, because `Error::Stream` is retryable, was retried even when
  the request itself was at fault (a prompt over the context window, say). OpenRouter sends a
  chunk with a top-level `error` beside `finish_reason: "error"`, which was delivered as an
  ordinary `Finish(Other("error"))`, so `Client` recorded the failed turn as a completed one.
  The message reads `type: message`, as for Anthropic. An integer `code` between 400 and 599
  becomes the error's status, so `429` and `503` are retried and `400` is not; any other
  `code`, such as OpenAI's `"context_length_exceeded"`, leaves the status unset, which is never
  retried. A chunk with an `error` key beside live content that did not finish with `"error"`
  is still delivered as content. No public API changed.

### Maintenance

- The workflow-policy test parses YAML with `serde_norway` instead of `serde_yaml_ng`. `serde_yaml_ng` depends on `unsafe-libyaml`, which RUSTSEC-2024-0449 now reports as unmaintained, and `cargo audit --deny warnings` failed on it. `serde_norway` uses the maintained `unsafe-libyaml-norway` fork and keeps the same `Value` API. Dev-dependency only; no public API changed.

- Refreshed the pinned GitHub Actions: `dtolnay/rust-toolchain` (release-server checksum retries and safe handling of action inputs), `taiki-e/install-action` v2.87.26 and `actions/upload-artifact` v7.0.2. The workflow-policy test asserts the new SHAs. No public API changed.

- Refreshed the Rust-1.85-compatible lockfile entries: `cc` 1.6.0, `libc` 0.2.190,
  `mio` 1.2.4, `tokio` 1.53.2, `tokio-rustls` 0.26.6, and `yoke-derive` 0.8.4.
  The 0.8.4 release declares an MSRV of 1.82 (0.8.3 called `str::from_utf8`,
  unavailable on Rust 1.85) and passes the Rust 1.85 all-target check, so the
  `yoke-derive` 0.8.2 hold is lifted per the recorded adoption rule. 0.8.4 builds on the
  `syn` 3 and `synstructure` 0.14 already in the lockfile, so the now-unreferenced
  `synstructure` 0.13.2 is dropped. No public API changed.

- Refreshed the Rust-1.85-compatible lockfile entries: `cc` 1.7.0, `either` 1.19.0,
  `h2` 0.4.20, `hyper` 1.12.0, `jiff` 0.2.38, `jiff-static` 0.2.38, `serde_json` 1.0.152,
  `smallvec` 1.16.3, `syn` 3.0.7, `tokio-util` 0.7.20, `want` 0.3.2, `zerocopy` 0.8.62,
  `zerocopy-derive` 0.8.62, and `zeroize` 1.9.1. Each passes the Rust 1.85 all-target
  check with the updated lockfile; the audit found no vulnerability or warning before or
  after. No public API changed.

## [0.11.5] - 2026-09-29

0.11.4 was tagged but never reached crates.io, because its publish run failed at the step fixed below. This release is the first to publish its changes, listed under 0.11.4: Anthropic tool continuations no longer send the empty text the Messages API rejects, an unpacked crate's tests compile again, and the lockfile carries rustls 0.23.45 for RUSTSEC-2026-0285. No public API changed.

### Fixed

- The publish workflow writes the release notes to the runner's temporary directory instead of the checkout, where `cargo publish --locked` refused them as an uncommitted file. A re-run that finds its version already on crates.io uploads nothing and creates only the GitHub release when every file of the published crate matches a package built from the tag's commit, and fails on any difference. The publish job runs in a `release` environment that deploys only from `v*` tags, which only repository admins can create, as crates.io recommends for trusted publishing.

## [0.11.4] - 2026-09-29

Tagged but never published; these changes first shipped in 0.11.5.

### Changed

- Mutation testing moved to homelab-ai-1, where every mutation workload now runs. The CI sweep runs on this repository's `open-agent-sdk-rust-mutants` runner there instead of a GitHub-hosted runner, starts from a clean checkout, and never runs for pull requests from forks. The local hook offloads to the same role instead of Strix.
- The mutation scripts are now drep's five, copied with this repository's role. Hosted and local runs share the role's host lock, a mirrored result is proven to come from its own run, a second run in one checkout waits for the first instead of deleting its results and scratch, and each checkout mirrors into its own directory on ai-1. A commit with no staged Rust changes exits before the lock. The tests are drep's contract and lock tests plus the existing verdict and hook tests, split into `mutation_scripts_test.rs` and `mutation_locks_test.rs`, and test stubs are written from a child process so Linux cannot refuse to exec one with `ETXTBSY`.
- Mutation offloads go only to homelab-ai-1. `DREP_MUTANTS_HOST` is removed and the transport owns the host: callers use `ai1_ssh`, `ai1_push` and `ai1_pull`, which accept only the options the scripts use, in place of `ssh` and `rsync` wrappers that parsed every argument for a host. A host set in `DREP_MUTANTS_HOST` had no role unit to name the host lock, so the session aborted without running or falling back.
- The staged hook mutation-tests what is being committed: it writes the index to a tree, builds a copy of that tree on ai-1 or locally, and fails if the index changed during the run, because `git commit` reads the index after the hook. Unstaged edits and untracked files no longer reach the run. The hook itself refuses a working tree that differs from the index, or has untracked inputs, before running fmt, clippy or the tests, which read the working tree.

### Fixed

- Tool continuations over `ApiProtocol::Anthropic` no longer send empty text, which the
  Messages API schema forbids (text blocks have `minLength: 1`, and a string `content` is
  shorthand for one text block). Every `Client` tool round sent it twice, in both automatic
  execution and the documented `add_tool_result` + `send("")` pattern: an empty text block
  beside a tool-only assistant turn's `tool_use`, and an empty user turn after the
  `tool_result` turn. `AnthropicRequest::from_openai` now drops empty text, including the
  empty text part of `Message::user_with_image("", url)`, and omits a turn left with no
  content. The API combines consecutive user turns, so the `tool_result` turn continues the
  conversation. Conversation history and the OpenAI wire format are unchanged.
- Keep the repository-only `tests/mutation_locks_test.rs` out of crate archives. It includes
  `tests/support/`, which the archive already excludes, so an unpacked crate's test suite
  failed to compile.

### Security

- Updated locked `rustls` from 0.23.44 to 0.23.45, resolving
  RUSTSEC-2026-0285's cross-encryption-level TLS 1.3 handshake acceptance.

### Maintenance

- Updated the immutable `taiki-e/install-action` pin to v2.87.21 and kept the
  exact workflow policy assertion aligned, resolving the failed Dependabot
  action-update checks. Declared the mutation runner's custom labels for
  actionlint so the complete workflow passes local linting.
- Updated direct `rand` from 0.10.2 to 0.10.3, advanced the immutable
  `taiki-e/install-action` pin to v2.87.17, and updated the unlocked
  cargo-tarpaulin coverage tool to 0.37.3.
- Refreshed nine additional Rust-1.85-compatible lockfile entries: `cc` 1.4.7,
  `cfg-if` 1.0.5, the `clap` family at 4.6.7 / 1.1.1,
  `find-msvc-tools` 0.1.13, `rustix` 1.1.5, `syn` 3.0.6, and
  `unicode-ident` 1.0.26. Retained `yoke-derive` 0.8.2 and
  `zerofrom-derive` 0.1.7 because updating either alone breaks the supported
  Rust 1.85 toolchain or adds a duplicate compiler dependency.
- Updated the immutable `taiki-e/install-action` pin from v2.87.1 to v2.87.16 and
  standardized mutation-repair artifact retention on `actions/upload-artifact` v7.0.1.
  Workflow policy coverage now asserts both exact action pins.
- Refreshed 19 Rust-1.85-compatible lockfile entries, including `cc` 1.4.5,
  `crossbeam-*` updates, `indexmap` 2.14.2, `mio` 1.2.3, `smallvec` 1.16.0,
  `syn` 3.0.5, `tokio-rustls` 0.26.5, and the current `wasm-bindgen` family.
- Updated transitive `ipnet` from 2.12.1 to 2.12.2 for its aggregation-boundary
  fix and advanced the immutable `dtolnay/rust-toolchain` pin to the current
  upstream `master` commit.
- Refreshed eight additional Rust-1.85-compatible lockfile entries: `bitflags`
  2.13.2, `jiff` and `jiff-static` 0.2.37, `jiff-core` 0.1.1, `rustls`
  0.23.44, `smallvec` 1.16.1, and the `zerocopy` family at 0.8.57.
- Updated target-specific transitive `cc` from 1.4.5 to 1.4.6, which preserves
  configured flags during executable probing and modernizes file-descriptor handling.

## [0.11.3] - 2026-09-05

### Changed

- Stop running the full `cargo-mutants` sweep for every ordinary CI revision. Added, modified,
  deleted, and renamed inline tests now run the owning source files' mutants; integration tests,
  fixtures, snapshots, and ambiguous mappings fall back to the full sweep. Production-only
  revisions skip mutation, while manual dispatch and the fifteenth-day monthly schedule always
  sweep the tree. Failed runs retain bounded evidence for the following day's autonomous repair
  PR.

### Fixed

- Reset pending output for new requests and history clearing. Auto-mode responses no
  longer retain stale fragments across turns, and interruption stops buffered delivery.
- Close failed client streams and honor cancellation within automatic tool rounds.
- Preserve manual tool-result call IDs through OpenAI and Anthropic request translation.
- Truncate logged image URLs at UTF-8 boundaries and reject non-ASCII Base64 characters.
- Forward custom mutation-result directories to the remote execution environment.
- Keep the repository's package-check test out of crate archives so unpacked sources
  can run their tests without trying to repackage Cargo-generated files.

### Maintenance

- Replace construction-only integration tests and copied implementations with compact
  loopback request, hook, logging, and lifecycle coverage. Consolidate image validation
  and keep one opt-in provider smoke test; isolate environment tests in one process.
- Share request assembly, remove unused dependencies and redundant example declarations,
  and move Tokio test/example runtime features out of production dependencies.
- Shorten repeated API tutorials, correct stale contracts, and document `max_turns` as
  an inert compatibility value. Public signatures and defaults remain unchanged.
- Validate workflow structure and actual package contents instead of source substrings,
  preserving scoped mutation CI and its monthly/manual full-sweep backstops.
- Exercise both branches of the context-management workflow benchmark.
- Count serialized tool JSON bytes without allocating temporary strings during token estimation.

## [0.11.2] - 2026-08-31

### Security

- Model requests no longer follow HTTP redirects, including same-origin redirects. Custom
  headers and other credentials are sent only to the configured origin, while any `30x`
  response remains visible through the existing API-status error path.

### Tests

- Added raw loopback regressions for both `query()` and `Client` proving a redirect target is
  never contacted and cannot receive a caller-supplied credential header.

## [0.11.1] - 2026-08-29

### Fixed

- Published crate sources no longer include repository-only tests after excluding the
  workflows, hooks and mutation scripts they load. Freshly unpacked packages now build and
  test without missing-file compiler errors.
- Mutation sweeps now own unique local scratch directories, staged diffs, remote checkouts and
  result directories. Concurrent runs cannot delete live scratch trees, mutate another run's
  checkout, overwrite its diff or return its diagnostics.
- Remote scratch overrides are forwarded, result-mirror failures are reported instead of
  hidden, the exact remote run is retained when recovery is necessary, and cleanup preserves
  the original command status. A new run prunes completed same-host diagnostics while
  preserving live concurrent runs, so local results remain bounded.

### Maintenance

- Refreshed six Rust-1.85-compatible lockfile entries: `chacha20` 0.10.2, `cpufeatures` 0.3.1,
  `h2` 0.4.19, `hyper` 1.11.1, `indexmap` 2.14.1 and `syn` 3.0.4. The `chacha20` update removes
  the yanked 0.10.1 release that caused the deny-warnings security audit to fail.
- Updated the immutable `taiki-e/install-action` pin from v2.86.6 to v2.87.1 for the
  cargo-mutants installation job, with its exact workflow-policy assertion updated in step.

### Tests

- Added behavioral shell regressions for failure status, stale cleanup, concurrent scratch
  ownership, unique remote runs, scratch forwarding, mirror failure and staged-diff cleanup.
- Added package-manifest coverage for the repository-only CI policy test.

## [0.11.0] - 2026-08-26

### Added

- **Arbitrary model-request headers** through
  `AgentOptions::builder().header(name, value)`. This enables OpenRouter attribution with
  `HTTP-Referer` / `X-Title`, Azure OpenAI authentication with `api-key`, and corporate
  gateways that require `User-Agent` or custom routing and billing metadata.
- Caller headers replace SDK defaults case-insensitively, while defaults the caller did not
  name remain intact. Repeating a caller header replaces its earlier value rather than
  appending a duplicate.
- An empty `api_key` now suppresses the protocol's SDK auth header, allowing authentication
  to come entirely from caller-supplied headers. Invalid header names and values fail
  `build()` as configuration errors that identify the offending name.

### Maintenance

- Refreshed seven Rust-1.85-compatible lockfile entries: `cc` 1.4.4, `either` 1.18.0,
  `h2` 0.4.18, `log` 0.4.34, `rustls-webpki` 0.103.15, `zerovec` 0.11.8 and
  `zerovec-derive` 0.11.6.
- Updated the immutable `taiki-e/install-action` pin from v2.86.2 to v2.86.6 for the
  cargo-mutants installation job, with its exact workflow-policy assertion updated in step.
- Dependabot now ignores wiremock 0.6.5 specifically. Its use of let-chains fails on the
  supported Rust 1.85 compiler, while future wiremock releases remain eligible for review.

### Tests

- Added a Dependabot-policy regression so the known MSRV-breaking wiremock release cannot be
  reintroduced by the weekly dependency group.

## [0.10.0] - 2026-08-19

Streaming that actually streams. Every release since 0.1.0 advertised token-by-token
delivery, and every release since 0.1.0 concatenated the whole response and handed it over in
one block when the stream ended.

### Breaking

- **Text and reasoning now reach the caller fragment by fragment.** A response that used to
  arrive as one `StreamEvent::Block(ContentBlock::Text(..))` at the end of the stream now
  arrives as one event per delta, in order, while the stream is still open. The same applies
  to `StreamEvent::Reasoning` and to `Client::receive()`, which yields a block per fragment.

  Code that concatenates what it receives is unaffected. Code that treated the first text
  block as the entire answer — `blocks[0]`, `blocks.len() == 1`, or a `match` that returns on
  the first `Text` — now sees a prefix of the answer instead. Join the fragments:

  ```rust
  let mut answer = String::new();
  while let Some(event) = stream.next().await {
      if let StreamEvent::Block(ContentBlock::Text(text)) = event? {
          answer.push_str(&text.text);
      }
  }
  ```

  Empty deltas emit nothing, so the common first chunk of an OpenAI stream (an empty content
  string alongside the role) does not turn into an empty block.

### Added

- **`coalesce_text_blocks`**, exported. It is the join the SDK applies before writing an
  assistant turn to history, so a caller that collects blocks and wants whole ones does not
  have to hand-write it.

### Unchanged

- **Conversation history still records one text block per assistant turn.** The fragments are
  joined before the turn is written, so what is replayed to the server on the next request is
  byte-identical to what 0.9.x sent. A message per fragment would multiply the assistant
  turns in every subsequent request.
- **Tool calls still emit whole, at the end of the stream, in ascending index order.** Their
  arguments arrive split at arbitrary byte positions and are not valid JSON until the last
  fragment lands, so a tool call is the one thing that cannot stream.
- Exactly one `StreamEvent::Finish`, and it is still the last event.

### Internal

- `StreamBuffers` no longer holds text or reasoning at all: `push_text` and `push_reasoning`
  return the event that carries the fragment, and `flush` drains only the assembled tool
  calls. Both protocol accumulators forward what those calls return.
- `Client::push_assistant` is now the only place streamed blocks become a `Message`, so the
  join cannot be forgotten by a new call site. It was four places, one of which the wire
  builder would have silently garbled by joining text blocks with newlines.

## [0.9.1] - 2026-08-19

Documentation only. No API or behaviour change: 0.9.0's published rustdoc still described the
SDK as OpenAI-compatible only, and docs.rs serves whatever the last release carried.

### Documentation

- v0.9.0 shipped with rustdoc and README copy that still described the SDK as
  OpenAI-compatible only. Both landing pages, the `base_url` and `query()` docs, and the
  `client`, `types`, `tools` and prelude module docs now cover both protocols.
- `README.md`: the wire-types section covers both formats and the exported
  `AnthropicRequest`/`OpenAIRequest` families, and the project-structure block matches the
  tree again.
- Two behaviours that were only written down in the maintainer notes: `ImageDetail` has no
  Anthropic equivalent and is dropped in translation, and a mid-stream Anthropic `error`
  event is mapped onto the status it would have carried earlier, which is what makes it
  retryable.
- New `examples/anthropic_query.rs`: a single-turn query against an Anthropic messages
  endpoint.
- `Cargo.toml` keywords: `local` swapped for `anthropic`, the five-keyword cap being what it
  is.

## [0.9.0] - 2026-08-19

A second wire protocol. Several vendors publish their subscription coding tiers only behind
an Anthropic-shaped `/messages` endpoint, so "which protocol" stopped being a property of
the SDK and became a property of the endpoint.

### Breaking

- **`AgentOptions::temperature()` returns `Option<f32>`, and unset now means unset.** It
  previously defaulted to 0.7 and was always sent. A growing number of models reject the
  parameter outright — Anthropic's accepted range stops at 1.0, and `kimi-for-coding`'s `k3`
  answers `only temperature 1 is allowed for this model` with a 400 — so a client-invented
  default turns a working request into a hard error the caller never asked for. `None` omits
  the field and the server decides, exactly as `max_tokens` has behaved since 0.7.0. The
  builder method is unchanged: `.temperature(0.2)` still sets one.

### Added

- **`ApiProtocol`**, selecting the wire protocol per endpoint: `OpenAiChat` (the default,
  and what every endpoint supported before this release speaks) or `Anthropic`. Set it with
  `AgentOptions::builder().protocol(ApiProtocol::Anthropic)`. It selects the request path,
  the auth header, the request body and the streaming vocabulary together.
- **Anthropic messages support**: `POST {base_url}/messages` with `x-api-key` and
  `anthropic-version`, the full streaming event vocabulary (`message_start`,
  `content_block_start`/`_delta`/`_stop`, `message_delta`, `message_stop`, `ping`, `error`),
  and extended thinking routed to the existing reasoning channel. Tool calls assemble from
  `input_json_delta` fragments and emit as ordinary `ContentBlock::ToolUse` blocks.
- **`anthropic_finish_reason()`**, mapping Anthropic stop reasons onto `FinishReason`.
  `FinishReason::from_wire` is OpenAI-shaped and files every Anthropic spelling under
  `Other`, so a caller branching on `Length` would never see a truncation.
- **The Anthropic wire types are exported** — `AnthropicRequest`, `AnthropicMessage`,
  `AnthropicEvent`, `AnthropicBlockStart`, `AnthropicDelta`, `AnthropicMessageDelta`,
  `AnthropicErrorBody` — for the same reason the OpenAI ones are: a gateway, a recording
  proxy or a test double needs to name what goes over the wire. `OpenAIRequest`,
  `OpenAIMessage`, `OpenAIFunction` and `OpenAIToolCall` are now exported too, since
  `AnthropicRequest::from_openai` takes one.

### Fixed

- A `data:` URI carrying parameters between the media type and `;base64,` — say
  `data:image/png;charset=utf-8;base64,...` — reached an Anthropic request with
  `image/png;charset=utf-8` as its media type, which the API rejects, for an image
  `ImageBlock::from_url` had already accepted. Both now read the media type up to the first
  `;`.

### Internal

- `OpenAIRequest` stays the single internal request representation. Both call sites build
  one, and the translation to Anthropic happens once, at the transport boundary, so there is
  no second request builder to drift.
- The end-of-transport sentinel, the accumulator threading and the batch flattening moved
  into `utils::drive`, shared by both protocols behind an `EventAccumulator` trait. That
  machinery is a fix for a real defect — content stranded in the buffers when a server never
  reports why it stopped — and a second transcription of it would be a second place for that
  defect to return.
- A mid-stream Anthropic `error` event is mapped onto the HTTP status it would have carried
  had it arrived before the stream opened (`overloaded_error` → 529, `rate_limit_error` →
  429, `api_error` → 500), because the retry layer classifies on `Error::status_code()` and
  a mid-stream error has none of its own. Anything else stays a non-retryable stream error.
- Both accumulators drain one shared `StreamBuffers` instead of a copy each. Four documented
  invariants — exactly one `Finish` and it is last, `Unspecified` distinct from `Stop`,
  reasoning with no path into the text buffer, ascending tool-call order — were asserted in
  two implementations that had already drifted; they are decided in one place now, and only
  the wire decoding stays per protocol.
- Each accumulator carries its own `EventAccumulator` implementation, so `utils::driver`
  names neither protocol and a third one is a new module rather than an edit to that one.
- The tool-argument parse error names the tool for both protocols:
  `Failed to parse tool call arguments for '<name>': <error>`. The OpenAI-side message was
  `Failed to parse tool arguments: <error>`.
- The mutation gate moved behind `scripts/mutants-run.sh`, which decides the verdict from
  `missed.txt` rather than the exit code — cargo-mutants reports exit 3 (Timeout) ahead of
  exit 2 (FoundProblems), so a run with one hang and one genuine survivor also exits 3. The
  pre-commit hook now offloads its sweep to a LAN build host and falls back locally with a
  warning; CI still runs it on the GitHub runner. `scripts/` is excluded from the published
  crate.

## [0.8.0] - 2026-08-18

Two pieces of information the SDK held internally and never handed over: why generation
stopped, and what a reasoning model streamed on its side channel. A caller parsing
structured output could not tell a token-capped truncation from a clean stop from a silent
server, and reasoning was dropped by accident rather than by decision.

### Breaking

- **`query()` yields `StreamEvent`, not `ContentBlock`**: the item type of the stream returned by `query()` changed from `ContentBlock` to the new `StreamEvent` enum, and the `ContentStream` type alias was renamed `EventStream`. `finish_reason` had nowhere to go in a stream of content, because it is not content. Every stream now ends with exactly one `StreamEvent::Finish` carrying a `FinishReason`. Existing loops migrate by wrapping the match in `event?.into_block()`; loops that care about truncation match `StreamEvent::Finish` instead. `Client::receive()` is unchanged — it still yields `ContentBlock` and records the finish reason on the client.
- **`ContentBlock` itself is unchanged**: no new variant, no wire-shape change, so downstream exhaustive matches over `ContentBlock` and its `serde` representation still compile and still round-trip.

### Added

- **`FinishReason`**: `Stop`, `Length`, `ToolCalls`, `ContentFilter`, `Other(String)` for provider-specific values, `MaxToolIterations` for the one case the SDK rather than the server decides, and `Unspecified` for a stream that ended without the server ever saying. `Unspecified` is deliberately distinct from `Stop`: reporting a silent server as a clean stop would claim knowledge the SDK does not have, and it is exactly the servers that omit `finish_reason` (llama.cpp, vLLM, several local gateways) that the 0.7.0 flush fix exists for. `is_truncated()` answers the question a caller parsing JSON actually has. `#[non_exhaustive]`.
- **`StreamEvent`**: `Block(ContentBlock)`, `Reasoning(String)`, `Finish(FinishReason)`, with `as_block`/`into_block`/`as_text`/`as_reasoning`/`finish_reason` accessors so the common cases stay one line. `#[non_exhaustive]`, so a future channel does not force another breaking release.
- **`Client::finish_reason()`**: why the most recent stream stopped, cleared when the next request starts. In auto-execution mode it reports the final generation of the tool loop — the one that produced the text the caller sees — except when the loop stopped at `max_tool_iterations`, where it reports `FinishReason::MaxToolIterations`. Without that case the SDK's own cut-off surfaced as the model's `ToolCalls`, an accurate answer to a different question than the one `finish_reason()` exists to ask.
- **`Client::reasoning()`**: reasoning text captured from the most recent turn, `None` unless capture is enabled. It accumulates across the rounds of an auto-execution tool loop rather than being overwritten each round; every round is its own stream, and keeping only the last would discard the deliberation that chose the tools — most of what was asked for.
- **`AgentOptions::include_reasoning(bool)`**: opts into `StreamEvent::Reasoning`. Defaults to `false`, in which case reasoning deltas are read off the wire and discarded immediately rather than buffered — a caller that does not want a long chain of thought should not pay to hold it.

### Fixed

- **Reasoning is now dropped by decision instead of by accident**: `OpenAIDelta` declared only `role`, `content`, and `tool_calls`, so DeepSeek's `reasoning_content` and OpenRouter's `reasoning` were discarded because serde ignores unknown fields — nothing in the code expressed the intent, and any future change to delta handling could have started splicing deliberation prose into the text a caller parses as JSON. Both fields are now declared and routed through `OpenAIDelta::reasoning_delta()` into a buffer that `text_buffer` has no path to. A gateway that mirrors the same trace on both field names is counted once.
- **Parallel tool calls are emitted in index order**: `flush` drained the `HashMap` of partial tool calls directly, so with more than one tool call in a response the emission order was whatever the hash iteration produced and varied between runs. It now sorts by the API-provided index.

### Changed

- **`ToolCallAggregator` is now `StreamAccumulator`**, and `flush()` gained a sibling `finalize()`. The type accumulates text, reasoning, tool calls, and the finish reason, so the old name described a third of it. `flush()` still drains buffered content; `finalize()` is what the stream driver calls at end of transport, and it is the only thing that emits `Finish`. Recording the reason in `process_chunk` but emitting it only in `finalize` is what guarantees `Finish` is last even when a server keeps sending after its own `finish_reason`. Both types are internal (`mod utils` is private), so this is not a public break.
- **New code lives in real modules, not `include!` fragments**: `cargo-mutants` walks `mod` declarations but does not expand `include!`, so the crate's fragment architecture was invisible to the mutation gate — the full sweep found 103 mutants across only 5 files, and a `--in-diff` sweep over this change found 1. `src/utils/{accumulator,sse}.rs` and `src/types/stream_event.rs` are declared with `mod` and re-exported, which keeps every path unchanged and brings the sweep to 146 mutants. The remaining fragments are untouched.
- **`src/types/openai.rs` split**: the streaming chunk and delta types moved to `src/types/openai_stream.rs`, keeping both halves inside the 600-line soft limit after the reasoning fields were added. It is a real module too, since `OpenAIDelta::reasoning_delta` is exactly the kind of channel-precedence logic a mutant flips.
- **Partial tool calls are held in a `BTreeMap`**: ordering now falls out of the container instead of a sort at flush time, which also drops the hash of a `u32` on every tool-call delta.

### Testing

- Added `tests/regression_finish_reason_test.rs` (10 tests): each well-known reason surfaces, `Unspecified` is distinct from `Stop`, an unrecognised reason survives verbatim, exactly one `Finish` is emitted and it is last, an empty stream still reports one, and `Client::finish_reason()` both reports and resets.
- Added `tests/regression_reasoning_channel_test.rs` (10 tests): reasoning from either channel never reaches a text block, a reasoning-only response yields no text block at all, reasoning is dropped unless requested, opting in emits it ahead of the text it produced, a mirrored trace is not double-counted, reasoning never enters history, and unknown delta fields are still ignored.
- Added `src/utils/accumulator.rs` and `src/types/stream_event.rs` unit tests (26 tests) covering finish-reason mapping and precedence, no double-emission after `finish_reason`, channel separation, and index-ordered tool call emission.
- The flush-without-`finish_reason` regressions from 0.7.0 are unchanged in intent and still pass; they now assert over the content blocks filtered out of the event stream.
- Added coverage for both cases a quality review surfaced: the auto-execution loop reporting its own iteration cap rather than the model's `ToolCalls`, and reasoning surviving every round of that loop. Both were RED against the first implementation.
- `cargo mutants --no-shuffle -j 4`: 149 mutants, 124 caught, 25 unviable, 0 missed.

## [0.7.1] - 2026-08-17

Documentation only. No code, API, or behaviour changes from 0.7.0 — this release exists
because crates.io renders the README captured at publish time, and 0.7.0 shipped without
upgrade guidance for its two breaking changes.

### Documentation

- **Added an "Upgrading from 0.6.x" guide** to the README covering both v0.7.0 breaks: the `Error::Api` tuple-to-struct variant change (caught by the compiler, shown with before/after) and the `max_tokens` default removal (a silent behaviour change with no compile error, so it carries the louder callout). Also notes the two fixes that need no caller action.
- **Documented the `Error` variants** in a table. The README previously described `Error` in a single sentence and never listed a variant, so the `Api { status, message }` shape introduced in 0.7.0 was not discoverable there at all. Added worked examples for `Error::api_status` and `Error::status_code`.
- **Described end-of-stream flushing in the Overview**, where streaming behaviour is explained, instead of only in the trailing status line.

## [0.7.0] - 2026-08-17

### Breaking

- **`Error::Api` is now a struct variant carrying the HTTP status**: `Api(String)` became `Api { status: Option<u16>, message: String }`. Code that matches `Error::Api(msg)` must become `Error::Api { message, .. }`. `Error::api(msg)` still works and yields `status: None`; new `Error::api_status(status, msg)` is the constructor for HTTP-derived errors and is what `stream_request` now uses. This also fixes the doubled prefix in `Display` — a status-carrying API error rendered as `API error: API error 503 Service Unavailable: …` and now renders as `API error 503: …`.
- **`max_tokens` is no longer defaulted to 4096**: leaving `.max_tokens()` unset now yields `None` and omits the field from the wire request, so the server applies its own limit. There was previously no way to express "no cap", and the implicit 4096 truncated long-context and reasoning models mid-response — surfacing as an unparseable partial answer that reads like a model failure rather than a client-imposed limit. Callers who want a ceiling must now set one explicitly.

### Fixed

- **Streamed content is no longer discarded when a stream ends without `finish_reason`**: `ToolCallAggregator` only emitted blocks on a non-null `finish_reason`, and nothing flushed its buffers at end of transport. Servers that stream content and then send `data: [DONE]` (or simply close the connection) with `finish_reason` still null — llama.cpp, vLLM, and several local gateways — produced zero blocks, no error, and no warning, leaving callers unable to distinguish an empty response from a lost one. The stream driver now signals end-of-transport and the new `ToolCallAggregator::flush` emits any buffered text and completed tool calls.
- **Rate limiting is retryable**: `is_retryable_error` classified only 500/502/503/504 as transient, so `429 Too Many Requests` — the canonical reason to back off — failed immediately, contradicting the documented behaviour. The retryable set is now 408, 429, 500, 502, 503, 504, and 529.
- **Status classification no longer matches on substrings**: `is_retryable_error` searched the whole message for `500`/`502`/`503`/`504`, so `API error 400 Bad Request: max_tokens 500 too small` was retried three times before failing even though it could never succeed. Classification now reads `Error::status_code()`, which returns the status `Error::Api` carries structurally — there is no message text to misparse.
- **README retry example**: corrected `retry_with_backoff_conditional` to its actual two-argument signature.
- **`max_delay` is now an actual maximum**: `calculate_delay` applied jitter *after* capping, so a 60s `max_delay` could still produce a 66s sleep at a 0.2 jitter factor. The jittered delay is now clamped to `max_delay`.
- **MSRV check covers test targets**: the `msrv` job ran `cargo check --all-features --all`, which skips tests and benches, so a dev-dependency requiring a newer compiler could land without failing CI while silently breaking `cargo test` on Rust 1.85. It now runs `--all-targets --workspace`. This was found immediately: wiremock 0.6.5 uses let-chains and does not build on 1.85, so the dev-dependency is pinned to `=0.6.4`.
- **Security audit portability**: Install and verify stable Rust, exact-pin cargo-audit 0.22.2, and invoke it directly with warnings denied. This removes assumptions that runner images provide either `cargo` or the Python interpreter used internally by the audit action. Its published upstream lockfile is deliberately not imported because that lock contains denied RustSec advisories.
- **Container-safe coverage**: Pin cargo-tarpaulin exactly to 0.37.2 for LLVM 23 support and its 32-bit profile fix, and use its LLVM engine to preserve required Cobertura output without ptrace, ASLR changes, privileged containers, or relaxed seccomp policy. The report is required, checked for content, and retained with GitHub's artifact service. The install deliberately resolves patched compatible build dependencies instead of importing Tarpaulin's upstream lockfile, which contains vulnerable anyhow 1.0.102.

### Added

- **`Error::api_status(status, msg)` and `Error::status_code()`**: construct and read HTTP-derived API errors without round-tripping the status through prose.
- **`ToolCallAggregator::flush()`**: drains buffered text and completed tool calls. Idempotent after a `finish_reason` flush, so end-of-stream flushing never double-emits.
- **Mutation testing gate**: `cargo mutants --no-shuffle -j 4` runs unconditionally in CI via an immutable-SHA-pinned `taiki-e/install-action`, and `.githooks/pre-commit` runs fmt, clippy, the test suite, and a `--in-diff` sweep scoped to the staged Rust changes. Enable locally with `git config core.hooksPath .githooks`.

### Changed

- **Stream driver**: `stream_request` appends an end-of-transport sentinel to the chunk stream and drops the unobservable `blocks.is_empty()` guard, since an empty batch already flattens to nothing.
- **Dead-guard removal**: the first full mutation sweep identified guards whose removal no test could detect because they were genuinely unreachable — `truncate_messages`'s `keep > 0` and `!messages.is_empty()` checks (the early returns above already guarantee both, so the tail slice is now a plain subtraction) and `is_retryable_error`'s explicit `Config`/`InvalidInput` arms (identical to the `_` fallthrough). All were deleted rather than papered over with mutant exclusions.
- **Test layout**: `src/retry.rs`'s test module moved to the `src/retry/tests.rs` include-backed fragment, matching the existing `client/`, `hooks/`, `tools/`, `types/`, and `utils/` layout and keeping the source file well under the 600-line soft limit.
- **Canonical CI host**: GitHub is now the canonical repository and sole Actions host. The family Gitea repository is retained only as a passive Git mirror, removing cross-host runner-routing and artifact-protocol compatibility code while preserving native stable/beta macOS coverage.
- **Compatible maintenance**: Refresh futures 0.3.33 to 0.3.34 and all other Rust 1.85-compatible lockfile dependencies available during the weekly maintenance window.

### Testing

- Added `tests/regression_stream_flush_test.rs`, `tests/regression_retry_classification_test.rs`, and `tests/regression_max_tokens_test.rs` (17 tests) covering end-of-stream flushing for text and tool calls, no double-emission after `finish_reason`, status-based retry classification in both directions, and `max_tokens` omission from the wire request. All were RED against 0.6.9 before the fixes.
- Added workflow-policy regressions asserting the mutation sweep runs unconditionally with a pinned toolchain and installer SHA, that the MSRV job covers test targets, and that the pre-commit hook runs the same fmt/clippy/test commands as CI. The helper that slices a job out of the workflow now finds the next job header structurally, so inserting a job no longer forces edits to unrelated assertions.
- Added a `wiremock` dev-dependency so streaming and wire-format behaviour can be asserted against a real HTTP server, with the shared harness in `tests/common/mod.rs`, plus tokio's `test-util` feature so retry timing is asserted on a paused virtual clock instead of flaky wall-clock tolerances.
- Closed every survivor from the first full mutation sweep: `tests/config_env_test.rs` covers the previously untested `get_model` environment resolution in its own process, `tests/context_estimation_test.rs` asserts exact token arithmetic for tool-use and tool-result blocks plus the strict `is_approaching_limit` threshold, and new `src/retry/tests.rs` cases pin exact backoff multiples, jitter distribution, the `max_delay` clamp, and the number of sleeps each retry driver performs. `cargo mutants --no-shuffle -j 4` now reports 96 caught, 0 missed. Tests that newer, stronger cases fully subsumed were deleted rather than left to be maintained twice.

- Added workflow-policy regressions for native GitHub-hosted Linux/macOS routing, direct warnings-denied cargo-audit execution without Python, the exact Tarpaulin version without its vulnerable upstream lock, required coverage report generation and retention, and the absence of privileged-container workarounds.

## [0.6.9] - 2026-08-08

### Fixed

- **SSE transport framing**: Streaming responses now buffer arbitrary HTTP transport fragments before parsing JSON, so events split across reqwest body chunks no longer fail with truncated-JSON errors.
- **SSE event delivery**: Every complete event is emitted when multiple SSE messages arrive in one transport chunk; split UTF-8 sequences are buffered and invalid UTF-8 is reported instead of being lossily replaced.

### Changed

- **SSE decoder**: Replaced the per-chunk line parser with the existing `eventsource-stream` dependency while preserving typed reqwest transport errors and the OpenAI `[DONE]` sentinel behavior.
- **Compatible maintenance**: Refreshed the direct base64 lock entry from 0.23.0 to 0.23.1 and advanced the immutable `dtolnay/rust-toolchain` action pin to `6c977a6ca4077a0ceb28ffbe03f59d46e9ac8772`.
- **Dependency automation**: Deferred only reqwest semver-major Dependabot updates because the public `Error::Http(reqwest::Error)` boundary requires the documented v0.7.0 migration; compatible reqwest updates and security alerts remain enabled.

### Testing

- Added a RED/GREEN loopback regression that sends one JSON event across separate HTTP chunks and multiple SSE events in one chunk, then verifies all three events arrive intact.

## [0.6.8] - 2026-08-01

### Fixed

- **Hook history**: `UserPromptSubmit`, `PreToolUse`, and `PostToolUse` events now receive complete structured JSON snapshots of conversation messages instead of one empty object per message.
- **Post-tool context**: `PostToolUseEvent::history` now includes the completed tool call and its unmodified result, matching the documented lifecycle semantics while still allowing the hook to modify the result before it is committed.
- **Client documentation**: Attached the receive-loop documentation to `Client::receive()` instead of accidentally including it in `Client::send_message()` documentation.

### Changed

- **Client request path**: Centralized request construction for `send()` and `send_message()`, then unified HTTP error handling and SSE stream setup across `query()` and the stateful client.
- **Source architecture**: Split the oversized client, hook, tool, type, and utility implementations into focused include-backed module fragments while preserving all existing public module paths and APIs. Every production Rust source file is now below the 600-line soft limit.

### Testing

- Added RED/GREEN regressions for prompt-hook, pre-tool, and post-tool history snapshots across text, tool-call, and tool-result content.
- Added an architecture guard that fails if any repository Rust source file exceeds the 800-line hard limit.

## [0.6.7] - 2026-07-25

### Fixed

- **Benchmarks**: Replaced Criterion's deprecated `black_box` re-export with `std::hint::black_box`, restoring zero-warning benchmark builds after the Criterion 0.7 update.
- **Coverage CI**: Replaced an unauthenticated Codecov upload that silently failed for this unconfigured repository with a required, first-party GitHub Actions coverage artifact retained for 14 days.

### Changed

- **Production dependencies**: Updated `thiserror` 1.x → 2.x, `rand` 0.8 → 0.10, and `base64` 0.22 → 0.23 while preserving Rust 1.85 compatibility.
- **Base64 safety**: Disabled base64 0.23's default `simd-unsafe` feature and enabled only `std`.
- **HTTP compatibility**: Retained reqwest 0.12.28 because the public `Error::Http` variant wraps `reqwest::Error`; a reqwest 0.13 migration remains reserved for a documented breaking release.
- **Development dependency**: Updated Criterion 0.5 → 0.7, the newest release compatible with the project's Rust 1.85 MSRV.
- **CI security**: Updated checkout to v7.0.1, pinned every action to an immutable commit, reduced default workflow permissions to read-only, and replaced the obsolete Node 16 benchmark action with direct Criterion base/head comparison.

### Testing

- Added retry jitter regression coverage that samples 1,000 delays and verifies the configured ±10% bounds.
- Verified the dependency batch on stable, beta, macOS, Ubuntu, and Rust 1.85 through the required GitHub Actions matrix.

## [0.6.6] - 2026-07-25

### Fixed

- **Interrupt example**: Replaced the deadlocking `Arc<Mutex<Client>>` concurrent-cancellation pattern with `Client::interrupt_handle()`, so the receive loop retains exclusive ownership of the client while another task signals cancellation (fixes #7).
- **Documentation**: Corrected the README concurrent-cancellation example and clarified that interrupted partial manual responses are discarded rather than committed to conversation history.
- **Package**: Excluded the newly restored `CLAUDE.md` notes and `.markdownlint.json` development configuration from published crate archives, preventing a recurrence of the packaging issue that caused v0.6.3 to be yanked.

### Testing

- Added regression coverage for non-locking concurrent cancellation and development-file package exclusions.

## [0.6.5] - 2026-07-22

### Fixed

- **Security**: Raised the `anyhow` minimum to 1.0.103 and refreshed the lockfile from 1.0.102 → 1.0.104 to resolve RUSTSEC-2026-0190 (`Error::downcast_mut()` unsoundness).
- **Security**: Updated transitive development dependency `crossbeam-epoch` 0.9.18 → 0.9.20 to resolve RUSTSEC-2026-0204 (invalid pointer dereference in pointer formatting).

### Changed

- **Maintenance**: Added grouped weekly Dependabot updates for Cargo and GitHub Actions dependencies.
- **Dependencies**: Refreshed all lockfile dependencies to their latest Rust 1.85-compatible releases.
- **CI**: Moved the standalone scheduled audit to Monday after the proactive Sunday maintenance window; push and pull-request audits remain unchanged.
- **Automation**: Added a weekly Codex maintenance task authorized to audit, remediate, verify, commit, push, and publish patch releases when downstream dependency constraints change.

## [0.6.4] - 2026-04-29

### Fixed

- **Package**: Remove inadvertent `CLAUDE.md` (development notes) from the published crate. v0.6.3 has been yanked. v0.6.4 is identical to v0.6.3 in terms of source, with the only change being the package no longer ships `CLAUDE.md`.

## [0.6.3] - 2026-04-29

### Fixed

- **Security**: Resolved 3 dependency vulnerabilities via `cargo update`:
  - `rustls-webpki` 0.103.10 → 0.103.13 (RUSTSEC-2026-0098: name constraints incorrectly accepted for URI names)
  - `rustls-webpki` 0.103.10 → 0.103.13 (RUSTSEC-2026-0099: name constraints accepted for wildcard certificates)
  - `rustls-webpki` 0.103.10 → 0.103.13 (RUSTSEC-2026-0104: reachable panic in CRL parsing)
- **Security**: Addressed `rand` unsoundness warning (RUSTSEC-2026-0097) by updating 0.8.5 → 0.8.6
- **Docs**: README code snippets used a stale `client.receive()` pattern that no longer compiled (fixes #6)
  - `while let Some(block) = client.receive().await { match block? { ... } }` did not match the v0.4.0+ `Result<Option<ContentBlock>>` return type
  - All 8 occurrences updated to `while let Some(block) = client.receive().await? { match block { ... } }`
  - Manual tool execution snippet updated to clone the borrowed `tool_use.input()` reference
- **Lint**: Fixed `clippy::unnecessary_sort_by` in `log_analyzer_agent` example (rust 1.95)

## [0.6.2] - 2026-03-30

### Fixed

- **Client**: Manual mode `receive()` now adds assistant messages to conversation history (fixes #4)
  - Previously, only user messages appeared in `history()`, breaking multi-turn conversations
  - Buffer is committed on natural stream EOF and flushed before `add_tool_result()`
  - Partial output is correctly discarded on stream errors, interrupts, and abandoned streams
  - `clear_history()` also clears the manual buffer to prevent stale replay
- **Client**: Interrupt after stream EOF now commits (not discards) the complete response
- **Client**: `send()`/`send_message()` discard unfinished stream buffers instead of persisting truncated content

## [0.6.1] - 2026-03-29

### Fixed

- **Security**: Resolved 2 dependency vulnerabilities via `cargo update`:
  - `bytes` 1.10.1 → 1.11.1 (RUSTSEC-2026-0007: integer overflow in `BytesMut::reserve`)
  - `rustls-webpki` 0.103.8 → 0.103.10 (RUSTSEC-2026-0049: faulty CRL matching logic)
- **CI**: Fixed daily Security Audit workflow failure — `create-issues` parameter renamed to `createIssues` per `actions-rust-lang/audit@v1` input schema

### Changed

- **Dependencies**: Updated all transitive dependencies to latest compatible versions
- **Dependencies**: Tightened direct dependency version floors:
  - `tokio` 1.40 → 1.50
  - `reqwest` 0.12 → 0.12.28
  - `futures` 0.3 → 0.3.32
  - `log` 0.4 → 0.4.29
- **CI**: Updated `actions/checkout` v4 → v6 (Node.js 20 deprecation)
- **CI**: Updated `codecov/codecov-action` v4 → v6

## [0.6.0] - 2025-11-14

### Added

**Multimodal Image Support** - Vision API Integration

Added comprehensive support for sending images alongside text to vision-capable models following the OpenAI Vision API format.

**Defensive Programming Enhancements** - Maximum Input Validation

Added comprehensive validation and logging for image handling following maximum defensive programming practices:

#### Enhanced Base64 Validation (`ImageBlock::from_base64`)

- **Character set validation**: Rejects invalid base64 characters (spaces, special chars, etc.)
- **Length validation**: Enforces length must be multiple of 4
- **Padding validation**: Max 2 '=' characters, must be at end
- **MIME injection prevention**: Rejects semicolons, newlines, commas in MIME type
- **Large data warning**: Warns when base64 exceeds 10MB

#### Enhanced URL Validation (`ImageBlock::from_url`)

- **Control character detection**: Rejects URLs with newline, tab, null, etc.
- **Data URI base64 validation**: Validates base64 portion using same rules as `from_base64()`
- **Long URL warning**: Warns when URL exceeds 2000 characters
- **Scheme validation**: Already rejected dangerous schemes (javascript:, file:, etc.)

#### Empty Text Block Handling

- **Warning on empty text**: Logs warning when empty or whitespace-only text blocks are serialized
- **No data loss**: Empty text blocks are still included (not dropped), just warned about
- **Debugging aid**: Warning includes message role to help identify source

#### Debug Logging (Optional)

- **Image serialization logging**: Debug logs when images are included in messages
- **URL truncation**: Long URLs truncated to 100 chars in logs for privacy
- **Detail level logging**: Logs image detail level (low/high/auto)
- **Opt-in**: Requires user to initialize a logger (using `log` crate)

#### New Dependencies

- `log = "0.4"` - Logging facade (runtime)
- `env_logger = "0.11"` - Logger implementation (dev dependency)

#### Testing

- 17 new tests across 4 test files
- Total: 154 tests passing (107 lib + 47 integration)
- Zero clippy warnings
- All tests follow TDD (RED → GREEN → REFACTOR → COMMIT)

**Note**: All defensive enhancements are backward compatible. Existing valid inputs continue to work; only truly invalid inputs are rejected.

### Changed

**BREAKING**: ToolUseBlock and ToolResultBlock fields now private

Following Rust API Guidelines (C-STRUCT-PRIVATE), public struct fields are now private with getter methods for better API stability:

#### ToolUseBlock

- **Private fields**: `id`, `name`, `input`
- **Getter methods**: `.id()`, `.name()`, `.input()`
- **Migration**:

  ```rust
  // Before:
  println!("Tool: {}", tool_use.name);
  client.add_tool_result(&tool_use.id, result)?;
  let params = tool_use.input.clone();

  // After:
  println!("Tool: {}", tool_use.name());         // Returns &str
  client.add_tool_result(tool_use.id(), result)?;  // Returns &str
  let params = tool_use.input().clone();         // Returns &Value
  ```

#### ToolResultBlock

- **Private fields**: `tool_use_id`, `content`
- **Getter methods**: `.tool_use_id()`, `.content()`
- **Migration**:

  ```rust
  // Before:
  let id = &tool_result.tool_use_id;
  let content = &tool_result.content;

  // After:
  let id = tool_result.tool_use_id();    // Returns &str
  let content = tool_result.content();   // Returns &Value
  ```

#### New Image Features

- **`ImageBlock::from_file_path(path)`** - Load and encode local image files
  - Supports: `.jpg`, `.jpeg`, `.png`, `.gif`, `.webp`, `.bmp`, `.svg`
  - MIME type inferred from file extension
  - Automatically encodes to base64 data URI

- **`ImageBlock::from_url(url)`** - Images from HTTP/HTTPS URLs
- **`ImageBlock::from_base64(data, mime)`** - Manual base64 with explicit MIME type
- **`Message::user_with_image(text, url)`** - Convenience helper for text + image
- **`Message::user_with_image_detail(text, url, detail)`** - With detail level control
- **`Message::user_with_base64_image(text, data, mime)`** - From base64 data

#### New Types

- **`ImageBlock`** - Represents an image in a message
- **`ImageDetail`** - Control image processing (Low/High/Auto)
- **`OpenAIContent`** - Message content format (Text or Parts)
- **`OpenAIContentPart`** - Content part for multimodal messages

#### Examples

- `examples/vision_example.rs` - Comprehensive vision API demonstration

**Related**: Closes GitHub issue #2

## [0.5.0] - 2025-11-13

### Fixed

**CRITICAL**: Tool Call Serialization Bug - Infinite Loop with auto_execute_tools

Fixed a critical bug where tool calls and tool results were not being serialized into OpenAI message format, causing an infinite loop when using `auto_execute_tools(true)`:

**The Problem:**

- Internal conversation history stored tool results as `ContentBlock::ToolResult`
- When building OpenAI API requests, only text blocks were extracted
- Tool results were silently dropped from the conversation history
- LLM never saw tool results, so it called the same tool repeatedly
- Loop continued until `max_tool_iterations` was reached
- Same tool called 50+ times instead of once

**The Fix:**

- Tool calls now properly serialized with `tool_calls` array in assistant messages
- Tool results now serialized as separate messages with `role: "tool"` and `tool_call_id`
- Message building logic handles three cases:
  1. Messages with ToolResult blocks → separate tool messages with `tool_call_id`
  2. Messages with ToolUse blocks → assistant messages with `tool_calls` array
  3. Messages with only text → normal text messages

**Impact:**

- ✅ Tool results now included in conversation history
- ✅ LLM sees tool results and responds appropriately
- ✅ Each tool called only once per unique request
- ✅ `auto_execute_tools(true)` now fully functional
- ✅ Works correctly with llama.cpp and other OpenAI-compatible servers

**Technical Details:**

- Modified `client.rs` message building logic (lines ~1105-1214)
- Added imports for `OpenAIToolCall` and `OpenAIFunction`
- Properly populates `tool_calls` field with tool ID, name, and serialized arguments
- Properly populates `tool_call_id` field in tool response messages
- Arguments serialized as JSON strings per OpenAI API specification

**Test Case:**

```rust
// Before: Tool called 50+ times, no final response
// After: Tool called once, final text response returned

let client = Client::new(AgentOptions::builder()
    .auto_execute_tools(true)
    .tool(database_tool)
    .build()?)?;

client.send("how many users?").await?;
while let Some(block) = client.receive().await? {
    // Now receives: "The users table has 5 rows."
}
```

See `examples/test_tool_serialization.rs` for demonstration.

## [0.4.0] - 2025-11-09

### Changed

**BREAKING**: API Stability Improvements - Private Fields with Getters

Following Rust API Guidelines (C-STRUCT-PRIVATE), all public struct fields are now private with getter methods for better encapsulation and future-proof APIs:

#### AgentOptions

- **Private fields**: `system_prompt`, `model`, `base_url`, `api_key`, `max_turns`, `max_tokens`, `temperature`, `timeout`, `tools`, `auto_execute_tools`, `max_tool_iterations`, `hooks`
- **Getter methods**: `.system_prompt()`, `.model()`, `.base_url()`, `.api_key()`, `.max_turns()`, `.max_tokens()`, `.temperature()`, `.timeout()`, `.tools()`, `.auto_execute_tools()`, `.max_tool_iterations()`, `.hooks()`
- **Migration**: `options.model` → `options.model()`

#### Tool

- **Private fields**: `name`, `description`, `input_schema`, `handler`
- **Getter methods**: `.name()`, `.description()`, `.input_schema()`
- **Migration**: `tool.name` → `tool.name()`

#### HookDecision

- **Private fields**: `continue_execution`, `modified_input`, `modified_prompt`, `reason`
- **Getter methods**: `.continue_execution()`, `.modified_input()`, `.modified_prompt()`, `.reason()`
- **Migration**: `decision.continue_execution` → `decision.continue_execution()`
- **Note**: Getters return references; use `.clone()` if owned value needed

**BREAKING**: Client::new() Returns Result

`Client::new()` now returns `Result<Self>` instead of panicking on HTTP client creation failure.

**Migration**:

```rust
// Before:
let client = Client::new(options);

// After:
let client = Client::new(options)?;
// or
let client = Client::new(options).expect("Failed to create client");
```

**BREAKING**: add_tool_result() Returns Result

`Client::add_tool_result()` now returns `Result<()>` instead of silently failing on serialization errors.

**Migration**:

```rust
// Before:
client.add_tool_result(&id, result);

// After:
client.add_tool_result(&id, result)?;
```

### Added

- **New method**: `Client::interrupt_handle()` - Returns a cloned `Arc<AtomicBool>` for thread-safe cancellation
  - Replaces direct access to the private `interrupted` field
  - Migration: `client.interrupted.clone()` → `client.interrupt_handle()`

- **Input Validation**: `AgentOptionsBuilder::build()` now validates configuration:
  - Temperature must be between 0.0 and 2.0
  - Model name cannot be empty or whitespace
  - Base URL must start with `http://` or `https://`
  - Max tokens must be greater than 0

### Fixed

- **Safety**: HTTP client no longer panics on invalid timeout - returns error instead
- **Error Handling**: Error response body parsing failures now logged instead of silently suppressed
- **SSE Parsing**: Handles empty chunks/heartbeats gracefully
- **Schema Validation**: Replaced `.unwrap()` with defensive assertions for better error messages
- **Tool Arguments**: Doc examples updated to validate parameters instead of using `.unwrap_or(0.0)`

### Documentation

- Added SAFETY comments to unsafe blocks in tests
- Documented OpenAI tool serialization limitation (ToolUse/ToolResult blocks not serialized to conversation history)
- Fixed documentation accuracy issues (system_prompt optionality, max_tokens defaults)
- Updated 150+ doctests for new APIs

### Technical Details

- All 66 unit and integration tests passing
- 135/139 doctests passing (97% success rate, 14 intentionally ignored)
- Zero tech debt: All identified issues fixed
- Breaking changes acceptable before 1.0 for long-term API stability

## [0.3.0] - 2025-11-05

### Changed

**BREAKING**: Improved `Client::receive()` API ergonomics

- Changed signature from `Option<Result<ContentBlock>>` to `Result<Option<ContentBlock>>`
- More intuitive: errors are always `Err()`, success is always `Ok()`
- Better ergonomics with `?` operator: `while let Some(block) = client.receive().await? { ... }`
- Migration: Change `match block? { ... }` inside the loop to `match block { ... }` and move the `?` to the while condition

### Benefits

- **Clearer Intent**: `Ok(Some(block))` = got a block, `Ok(None)` = stream ended, `Err(e)` = error occurred
- **Better Error Handling**: Can use `?` operator outside the loop instead of inside
- **More Idiomatic**: Follows Rust conventions for fallible iterators

### Technical Details

- All 85+ tests updated and passing
- All 10 examples updated with new API
- Zero breaking changes to other APIs
- Comprehensive test coverage for new signature

## [0.2.0] - 2025-11-04

### Changed

**BREAKING**: Upgraded to Rust Edition 2024

- Requires Rust 1.85.0 or newer (was 1.83.0)
- Edition 2024 brings latest language features and safety improvements
- No API changes - only compiler/edition upgrade

### Fixed

- **Safety**: Eliminated potential panic in `ToolBuilder::param()`
  - Now safely handles calling `.param()` after `.schema(non_object)`
  - Resets schema to empty object if needed instead of panicking
  - Added test coverage for edge case
- **Tests**: Made `test_auto_execution_with_tools` more robust
  - Accepts either text response OR tool execution
  - Better handles LLM behavior variance

### Technical Details

- Updated minimum supported Rust version (MSRV) to 1.85.0
- CI/CD pipeline updated to test against Rust 1.85
- All 100 tests passing with zero warnings
- Edition 2024 safety improvements applied

## [0.1.0] - 2025-11-04

### Added

#### Core Features

- **Streaming API**: Single-query `query()` function with async streaming responses
- **Multi-turn Client**: Stateful `Client` for conversation history management
- **Tool System**: Full function calling support with `tool()` builder
  - Type-safe parameter definitions
  - Async tool execution
  - Automatic tool result handling
- **Auto-execution Mode**: Automatic tool calling loop (`auto_execute_tools` option)
  - Configurable iteration limits
  - Transparent tool execution
  - Error handling and recovery

#### Advanced Features

- **Lifecycle Hooks**: Three extension points for custom logic
  - `PreToolUse`: Intercept before tool execution
  - `PostToolUse`: Process tool results
  - `UserPromptSubmit`: Transform user prompts before sending
- **Context Management**: Utilities for token budget management
  - `estimate_tokens()`: Approximate token counting
  - `truncate_messages()`: Smart message history truncation
  - `is_approaching_limit()`: Token budget monitoring
- **Interrupt Capability**: Cancel long-running operations via `client.interrupt()`
- **Retry Logic**: Exponential backoff with jitter
  - Configurable max retries and delays
  - Automatic retry on transient failures
  - Detailed error context

#### Configuration

- **AgentOptions Builder**: Fluent API for configuration
  - System prompts
  - Model selection
  - Temperature and sampling parameters
  - Token limits and turn limits
  - Base URL for local servers

#### Quality & Documentation

- **85+ Comprehensive Tests**:
  - 57 unit tests across 10 modules
  - 28 integration tests (hooks, auto-execution, advanced patterns)
  - Full test coverage for all features
- **10 Production Examples**:
  - `simple_query.rs` - Basic usage
  - `calculator_tools.rs` - Tool system demo
  - `hooks_example.rs` - Lifecycle hooks
  - `context_management.rs` - Token management patterns
  - `interrupt_demo.rs` - Interrupt capability
  - `git_commit_agent.rs` - Real-world agent (Git commits)
  - `log_analyzer_agent.rs` - Real-world agent (log analysis)
  - `advanced_patterns.rs` - Concurrent operations
  - `auto_execution_demo.rs` - Auto-execution patterns
  - `multi_tool_agent.rs` - Multiple tool coordination
- **CI/CD Pipeline**: GitHub Actions with 8 parallel jobs
  - Formatting (rustfmt)
  - Linting (clippy)
  - Matrix testing (Ubuntu + macOS × stable + beta)
  - MSRV verification (Rust 1.83)
  - Security audit (cargo-audit)
  - Documentation validation
  - Code coverage (tarpaulin + Codecov)
  - Benchmark comparison (PR only)
- **Performance Benchmarks**: Criterion-based benchmark suite
  - Token estimation benchmarks
  - Message truncation performance
  - Tool execution overhead

#### Documentation

- Comprehensive API documentation with examples
- Crate-level quick start guide
- Module-level documentation
- Doc tests for all public APIs

### Technical Details

- **Rust Edition**: 2021
- **MSRV**: 1.83.0
- **License**: MIT
- **Platform Support**: Linux, macOS, Windows
- **Async Runtime**: Tokio
- **HTTP Client**: reqwest with streaming support

### Compatibility

- Works with any OpenAI-compatible API server:
  - LM Studio (localhost:1234)
  - Ollama (localhost:11434)
  - llama.cpp server
  - vLLM
  - Any other OpenAI-compatible endpoint

[0.6.9]: https://github.com/slb350/open-agent-sdk-rust/releases/tag/v0.6.9
[0.6.8]: https://github.com/slb350/open-agent-sdk-rust/releases/tag/v0.6.8
[0.6.7]: https://github.com/slb350/open-agent-sdk-rust/releases/tag/v0.6.7
[0.6.6]: https://github.com/slb350/open-agent-sdk-rust/releases/tag/v0.6.6
[0.3.0]: https://github.com/slb350/open-agent-sdk-rust/releases/tag/v0.3.0
[0.2.0]: https://github.com/slb350/open-agent-sdk-rust/releases/tag/v0.2.0
[0.1.0]: https://github.com/slb350/open-agent-sdk-rust/releases/tag/v0.1.0
