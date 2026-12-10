# Reserved Evaluation Dataset

This file is included exclusively for reproduction of the
final bond-disjoint evaluation.

It was not used for model fitting, uncertainty calibration,
model selection, or development market-reference construction.

## Source and attribution

Open Source Bond Asset Pricing:
https://huggingface.co/datasets/OpenBondAssetPricing/CorporateBonds

Source revision:
a287eef0d09d12bd37d9d176fb9e39d6389b6e8a

Source file:
daily/daily_panel/stage1_daily_panel_2026.parquet

Source dataset license: CC BY 4.0
https://creativecommons.org/licenses/by/4.0/

Citation:
Dickerson, Robotti and Rossetti (2026).
The Corporate Bond Factor Replication Crisis. Working paper.
https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6088966

## Sampling

- Source parquet row group: 16 (zero-based).
- Sampling seed: 2026.
- Development bond identifiers excluded before sampling.
- Selected 300 distinct bond identifiers.
- Historical observations: 126,151.
- Eligible evaluation observations: 32,638.
- Eligible evaluation bonds: 74.
- Evaluation period: 2022 onward.
- Development/holdout identifier overlap: zero.

This is a filtered and sampled derivative of the source dataset.
It is not a representative random sample of the entire bond market.

SHA-256:
417264cdfa5ee341f829b0b951c49dbc5c453f62f658ac81f5f22343eced5dbc

## Scientific freeze

The evaluation was performed using frozen implementation commit:

098ce65cc2e387cba73e87099c8d00e6714ed48b

The file was copied into the submission repository only after
the frozen evaluation completed.

Earlier observations of holdout instruments are permitted for
historical inference. Their outcomes were excluded from fitting
and calibration.

The holdout tests unseen bond identifiers with prior observations,
not completely new instruments without price history.
