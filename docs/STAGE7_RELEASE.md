# Stage 7 release and provenance

The [primary protocol](../stage7/FREEZE.md) ran first in a local clone at commit `94768701de1b873dbd65c268e3ffb7707fd3e308`. The [local commit records](../evidence/stage7/provenance/local-commits.json) preserve the original commit bodies. They establish content and recorded order, without an independent timestamp. GitHub imported the pre-freeze tree unchanged at [4d0f50a](https://github.com/panuza1/Panu-Intelligence/commit/4d0f50a7f7dda8151fa0f74033ea8a00a4d8a213). Its Git tree is `571cecb28154368eaa829d5010676a42b168cf73`.

The supplemental diagnostics entered GitHub at [47552ed](https://github.com/panuza1/Panu-Intelligence/commit/47552ed6cffc4194ea478ab8dc68e9443c08e4cf). The original protocol then entered GitHub at [dd10895](https://github.com/panuza1/Panu-Intelligence/commit/dd10895a4ef45fc4a76646ab4bb5e14e0ffd6969). A new clone of this public commit ran the replication, using the same pinned inputs. The original local holdout had already been scored. The GitHub date applies to replication only.

## Evidence layout amendment

The pre-run guard accepted new results under `evidence/stage7/` and rejected the separate `evidence/stage7b/` directory during packaging. The commit introducing this note changes only the checkout guard in `stage7/verify.py` to permit the supplemental evidence path. It pins the verifier to this amendment. The experiment, pilot, tests, datasets, scoring rules and thresholds remain pinned to the public replication commit. The guard still refuses dirty checkouts, edited v1 files, missing manifests and subsequent code edits. Inspect the exact change with the command below.

```sh
git diff dd10895 HEAD -- stage7/verify.py
```

The original run, second local run and public replication have separate ledgers. Each JSON file records its own freeze. Timeouts may vary across hosts. The strict replay reports any difference, including a different set of timeouts.
