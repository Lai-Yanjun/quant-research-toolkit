本目录用于本地开发时存放 `Qlib` 示例数据和后续扩展数据。

真实 BTC 因子验证推荐放入日频或 4 小时 `csv/parquet` 数据，至少包含：

- `datetime`
- `open`
- `high`
- `low`
- `close`
- `volume`

可选字段：

- `instrument`

如果文件中没有 `instrument` 列，可在 CLI 里传入 `--instrument BTCUSDT`。
