# Pin daily research inputs independently of live market data

Use `caisen-full1000-20261207-v1` as the first **Frozen Research Snapshot** for 1,000-account strategy comparisons. Store the data outside the repository with a checksum manifest, and fail the run if inputs cannot be verified. Keep exploratory runs on live market data as an explicit CLI choice.

The fixed list alone cannot prevent drift when a quote refresh revises historical prices. A cutoff applied to the live directory cannot recover those overwritten values. Keeping the universe, CSVs, tick registry and cutoff together preserves the original inputs without adding market history to Git. A new data revision requires a new snapshot rather than rewriting the reference.
