# W5-FI03 sources

Real public Binance spot monthly one-hour klines, BTCUSDT and ETHUSDT, 2020 through 2024, exactly 120 locked archives.

Repository: https://github.com/binance/binance-public-data
Archive template: https://data.binance.vision/data/spot/monthly/klines/{symbol}/1h/{file}
Each official sidecar is the archive URL with .CHECKSUM appended.
Original columns: open_time, open, high, low, close, volume, close_time, quotevolume, trades, takerbuyvolume, takerbuyquote, ignore. Timestamps are milliseconds for these archives.

The author retains the frozen source lock, original CHECKSUM bytes, pinned upstream README, construction hashes and missing-day inventory. Raw final-period bars and final targets are not public worker inputs. Public availability is not a redistribution-clearance claim.
