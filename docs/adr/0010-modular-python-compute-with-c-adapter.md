# Modular Python Compute with Isolated C Acceleration Adapter

We are keeping Python as the primary backend and quantitative compute language, reorganizing the oversized recognition and research files into cohesive deep modules (`market_data`, `pattern_engine`, `decision`, `backtest`, `storage`, `api`) governed by `uv`, `ruff`, and `pyright`, while keeping the existing C99 IEEE-754 acceleration library behind a narrow compute adapter seam rather than rewriting the engine in Rust or Go right now.

## Considered Options

- **Big-bang rewrite into Rust or Go**: Rejected because `akshare`, `exchange-calendars`, the 690+ regression tests, and strict causal-prefix research parity live in Python, and cross-language rewrites multiply semantic drift risk.
- **Immediate Rust/PyO3 replacement of the C kernel**: Deferred until Python-side module seams are clean, avoiding dual toolchain complexity (`cargo`/`maturin`) while tackling the primary maintenance bottleneck first.

## Consequences

- Module restructuring proceeds incrementally via Strangler Fig slices while preserving causal prefix invariants and scan-backtest parity at every step.
- Future replacement of the C kernel with Numba, Cython, or Rust/PyO3 becomes a localized adapter swap without touching pattern rules or callers.
