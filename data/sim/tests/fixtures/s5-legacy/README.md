# NH-D71 historical S5 fixtures

The inputs come from the legacy story and full-null CSV builds at
`d6c3f4e303ff87b2b3f2db10d1633cb09941ba43` with its configured seed
`31102026` through 2025-12-31. The manifest records the build IDs,
configuration digests, source CSV digests and extracted input digests.

Each row contains one loan's observed days, asset cost and Customer Margin
in the prior 56-day window and during the loan. The manifest also records
regional handout cost and skill. The regression computes regional gain,
prorated display cost and Spearman rank from these inputs. It applies the
original 0.80 threshold to the historical story and full-null. Current
finance builds report a separate legacy diagnostic.

To reproduce the artifacts, run `hartland-sim build-world --legacy --csv
--until 2025-12-31 --run /path/to/story` on the frozen commit with its
locked environment. Run the same command with `--null` and a separate
output path for the full control. From the S4.1 branch, extract the fixture
with its locked Python environment.

```sh
python data/sim/tests/fixtures/s5-legacy/freeze.py /path/to/story /path/to/full-null /path/to/new-output
```
