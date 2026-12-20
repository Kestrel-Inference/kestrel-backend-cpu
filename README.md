# kestrel-backend-cpu

CPU reference and conformance backend plugin for **Kestrel Inference Runtime**.

Implements Kestrel Backend Plugin ABI v1.0 and the v1 model extension contracts
(`qwen4.ops`, `qwen4.qsa.ops`, `dflash2.ops`, `glimmer.ops`, `mistral5.ops`,
`kestrel.vision.ops`) as a pure-Rust cdylib. Used for host/plugin conformance,
CPU-only development, and as the reference oracle for GPU backends.

## Build & test

```bash
cargo test
cargo build --release
# crate is pinned to kestrel-core v1.0.0 via git dependency
```

The cdylib is `target/release/kestrel_backend_cpu.{dll,so,dylib}` (`kestrel_backend_cpu`).
Run conformance from a matching `kestrel-core` build:

```bash
kestrel conformance --plugin target/release/kestrel_backend_cpu.dll
```

Identity: `name=kestrel-backend-cpu`, `pluginVersion=1.0.0`, `abiMajor=1`,
`abiMinor=0`, vendor `cpu`.
