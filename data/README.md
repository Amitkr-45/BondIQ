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

## BondIQ V2 expanded dataset

The expanded research used the pinned upstream revision:

a287eef0d09d12bd37d9d176fb9e39d6389b6e8a

Source SHA-256:

1972c1be8c717b1234412175ea90cbfb5e7c1d01375e0956585e5cc4568beb29

Partition seed: 20261211.

All expanded instrument populations exclude the original
500 reference bonds and 300 V1 holdout bonds.

| Population | Instruments | Rows |
|---|---:|---:|
| Historical research | 1,000 | 345,599 |
| Recent research | 2,000 | 1,308,121 |
| Final holdout | 1,000 | 590,892 |

Exact partition identifiers and extraction metadata:

- research_v2/partition_manifest.json
- research_v2/dataset_metadata.json

The source panel was subsetted by instrument, filtered for
valid prices, restricted to the selected 13 columns, sorted,
and exported to Parquet.

### Bundled V2 final evaluation data

Filename:

evaluation/v2_holdout_bonds.parquet

SHA-256:

59917c1587ed58f8fbdabb89313705a438fdf08e853b6cc2597bd1a6fed9f2a4

The final evaluation data was excluded from fitting,
calibration and model selection.

The same CC BY 4.0 source attribution applies to this
modified dataset.

This is historical US corporate bond data. No validation
on Indian corporate bonds or other asset classes is claimed.
