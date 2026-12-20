# kestrel-backend-cpu

CPU 参考实现提供数值对照和插件一致性验证。让能力报告与实际支持的精度和算子一致，保留未报告显存的行为。

仅对接 Kestrel v1.0 C ABI，版本和能力不符直接报错。禁止透传异常、panic 或语言运行时类型。通用策略放回核心。热路径不读环境变量，禁止 Python 和 libtorch。保护用户改动，权重、缓存和产物留在仓外。

Rust 文件最多 800 行，lint 抑制需附可审查理由。运行 `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo test` 和 `cargo build`。使用 kestrel conformance 验证生成的插件。
同级有 kestrel-core 时遵循其 AGENTS.md，从核心目录执行 `bash scripts/check.sh --all`。按实际运行报告测试、设备、跳过项和未验证能力。
