# Dataset Documentation

## Original source

Open Source Bond Asset Pricing (OSBAP)
2026 public daily corporate bond panel.

Source:
https://huggingface.co/datasets/OpenBondAssetPricing/CorporateBonds

Project:
https://openbondassetpricing.com

## Citation

Dickerson, Robotti and Rossetti (2026).
The Corporate Bond Factor Replication Crisis.
Working paper.

https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6088966

## Licence

The original public dataset is published under
Creative Commons Attribution 4.0 International (CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

## Development sample

Filename: bond_sample.parquet

Source file:
daily/daily_panel/stage1_daily_panel_2026.parquet

Source row group: 0
Sampling seed: 42
Distinct bonds: 500
Observations: 336653
Selected columns: 13

Date range:
2002-07-01 to 2025-11-28

Local SHA-256:
51bc8ae000a8a91748e7cefdb87681b65cf02943ecd78eda3305d2fc56c62fc6

Repository revision observed during provenance inspection:
a287eef0d09d12bd37d9d176fb9e39d6389b6e8a

The original development extraction used the main branch
rather than an explicitly pinned revision.

## Modifications

The development sample was created by selecting a subset
of columns, filtering invalid or non-positive prices,
sampling bond identifiers, sorting observations
chronologically and exporting to Parquet.

## Limitations

- US corporate bond market data.
- Coupon rates and agency ratings are unavailable.
- Observed trading gaps are proxies for information
  staleness, not definitive measures of liquidity.
- The sample is not representative of the entire market.
- Observed transaction prices are noisy proxies for
  underlying fair value.

No claim of validation on Indian corporate bonds is made.
