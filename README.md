# ttr-hartland — the New Hartland

*Task tracking, plan and status: `project/hartland/` in Collite's task-tracking repo.*

**Hartland CZ Group** is a fictional Czech FMCG manufacturer: instant coffee under **Harcafé**, dried and instant
soups and noodles under **Harsoup**. Four legal entities — the Center (Hartland CZ s.r.o., Praha) and three factories
(Harcafé Kolín, Harcafé Hodonín, Harsoup Chrudim) — two distribution centres (Jirny, Modřice), twelve own Harcafé
shops with cafeterias, and six sales channels: key-account retail, small retail (with the station shops), the own
shops, web, vending and HoReCa. One world, one country, **Czech only** — every generated row, label and document is
Czech.

This repo holds all of it: the generator that simulates the company day by day into Postgres (a warm-up year 2023,
history from 2024-01-01), the answer key of the stories planted in that data, the documents rendered from it, the
TTR model (db · er · md · cn · lexicon cs) the agents read, the agents' configuration and the run-sets.

Hartland, its people, figures and documents are invented. The stores are real places from OpenStreetMap, appearing as
customers of a fictional supplier. Only their OpenStreetMap entries are used (name, kind, location), never any data
of their own.

## The reveal

The data hides six stories and a set of smaller anomalies — seasonality, TV promotions, the reps' hidden skills,
store clustering, display placement quality by manager group, discount efficiency — and the answer key is public:
[`data/stories/`](data/stories/) (the stories' parameters, a detector SQL per story, a probe per anomaly, the pinned
reps and customers). `just stories-check --csv RUN` runs it against a CSV build. Add `--null` for a full-null build.

## Quick start

```sh
uv sync                     # Python 3.13 + the locked dependencies
just                        # the recipes
just test                   # ruff · mypy --strict · pytest (the unit tier)
just test -m component      # the Postgres 16 tier (Docker for testcontainers, or HARTLAND_TEST_PG=<server DSN>)
```

### Display placement quality

`just build-world --csv --run story` selects the S5 story pilot. Use `--null` for its full-null control,
`--pilot skill-neutral` for the skill-neutral control, or `--legacy` to reproduce the historical generator path.
The new comparison covers the 24 months of 2024–2025. A shorter build reports S5 as `NOT_CERTIFIED`.

S5 reports the higher and lower groups' average forecast-based choice scores (`Q_H`, `Q_L`) and their gap
(`D = Q_H − Q_L`). A gap of `0.10` is ten percentage points. The audit includes all six regions and checks
whether the result holds over the full window and after removing each month and each pair of months.
Actual costs, idle assets and cancellations remain visible. Causal return is `NOT_ESTABLISHED` and H-C's causal
payback/withdrawal requirement remains open. The earlier outcome is recorded on [PR #22](https://github.com/Collite/ttr-hartland/pull/22).

The full-protocol CI workflow uses the published freeze hash and requires all ten registered seeds in the three
prescribed modes. A successful suite establishes the stated criterion for those thirty worlds. See the
[S5 answer key](data/stories/README.md) for the audit and certification commands.

The model verbs borrow a built ttr-core checkout at `toolchain.lock`'s ref — `TTR_CORE` (default `../tatrman`) — and,
for `load-model`, the metadata service's loader at `[veles].ttr-metadata` — `TTR_LOADER` (default `../ttr-loader`,
`just build-loader`). They refuse a ttr-core checkout at any other commit (exit 2, naming it, its HEAD and the lock's
ref): another toolchain's verdict is not the model's.

```sh
just verify-model           # the model suites (model/**/*.test.mjs)
just ddl-drift              # data/ddl/schema.sql ⇄ model/db
just check-model            # generated/ is current (`just regenerate` rebuilds it)
just load-model             # the model as the metadata service loads it, strict
```

### Check Metadata reader alignment offline

Use Python 3.11+ with PyYAML available to `python3 -I` on PATH. Activate the existing project environment
if needed. Supply local Git checkout roots, full lowercase 40-hex commit IDs and a separately authenticated
release record. The checker reads committed objects only and never fetches.

```sh
just check-veles-pin --offline \
  --hartland-commit "$HARTLAND_COMMIT" \
  --olymp "$OLYMP_REPO" --olymp-commit "$OLYMP_COMMIT" \
  --server "$SERVER_REPO" --image-source "$IMAGE_SOURCE" \
  --release-record "$RECORD_FILE" --record-sha256 "$APPROVED_RECORD_SHA256"
```

The example below shows the exact fields of a synthetic UTF-8 JSON record. Keep actual records private.
Use a regular file. The record and each Git input file are limited to 1 MiB.

```json
{
  "repository": "ghcr.io/collite/metadata",
  "tag": "metadata/v1.2.3",
  "source": "1111111111111111111111111111111111111111",
  "job_id": 123,
  "conclusion": "success",
  "digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
}
```

Independently verify that the successful image job (positive integer ID) built this repository and tag from
the named source and produced this OCI digest. Obtain the approved SHA-256 of the **record file bytes**
as 64 lowercase hex characters from that review. Hashing an unverified record cannot establish its authenticity.
Compare the same kind of OCI object on each side. An index and a platform manifest have different digests.

The checker reports the Hartland commit, reviewed parser and lock blobs, and all four exports. It requires
strict loading and checks the exact local Metadata tag and the paired grammar and Metadata library versions
at the image source. It checks each estate's repository, version and selected digest at the given Olymp commit.
The record's identity and digest comparisons must all pass, even if a different image shares the same digest.

- **0** means the supplied evidence and both configured estates agree.
- **1** means at least one well-formed comparison disagrees.
- **2** means missing, malformed or untrusted evidence. This takes precedence over mismatches.
  Without a record, the source result is still available and both digest comparisons are blocked.

This checks configured intent only. Strict loader verification, deployed certification and Studio's embedded
reader checks remain separate. The legacy `just check-veles-pin [<olymp-checkout> [<revision>]]` is diagnostic
only. It can fetch, invokes `gh`, assumes a same-number library tag and can skip a missing Olymp checkout.
Offline failures never fall back to that command.

## The map

```
ttr-hartland/
├── LICENSE · LICENSE-DATA.md                MIT · the ODbL for the OSM extract and the generated world
├── justfile · pyproject.toml · uv.lock      the verbs (data · model) · the generator package
├── modeler.toml · toolchain.lock            the model's manifest · the ttr-core and metadata pins
├── .github/workflows/                       data-gate (lint · types · tests · reference-check · ddl) · model-gate ·
│                                            regenerate (the model's, M0) · actions/toolchain (the ttr-core build)
├── data/
│   ├── inventory.yaml                       every table: the one source of the DDL, the load order, the db layer
│   ├── world.yaml                           every number of the company (sites, channels, salesforce, pricing, dials)
│   ├── stories/                             the answer key (public) · detectors/*.sql · probes/*.sql
│   ├── reference/                           calendar · kraj/okres + affluence · regions/areas · weather · names ·
│   │                                        catalogue · the OSM extract · promotion and letter templates
│   ├── ddl/                                 schema.sql · indexes.sql · views/grants.sql (rendered from the inventory,
│   │                                        committed, drift-checked) · views/<name>.sql (the views' SELECTs)
│   ├── schemas/                             the JSON Schemas of world.yaml, inventory.yaml, the stories, the
│   │                                        anomalies, and the promotion and visit-note templates
│   ├── sim/hartland_sim/ · sim/tests/       the generator
│   ├── recon/                               invariants · R0 · R1
│   ├── documents/<yyyy>/<mm>/               the rendered letters and sheets
│   └── build/                               outputs (ignored)
├── model/          db · er · md · cn · lexicon/cs · binding · layouts      (M0–M4)
├── generated/      the model and lexicon archives the cluster loads       (M0)
├── agents/         hartland.yaml · the Golem's Shem                       (M5)
├── automation/ · dashboards/                                              (empty until their efforts re-base)
├── run-set/        h-l/ (the twelve questions) · one-number/ · docwh/      (G5, DOC, M5)
└── scripts/        osm_extract_pbf.sh · toolchain-lock.py · regenerate-{local,push}.sh · ddl_drift.py (M0)
```

The generator's skeleton, the reference data (`data/reference/`, the catalogue included), `world.yaml`, the inventory
and its DDL exist today; each other folder arrives with the phase named above.

The day loop retains accepted picks and their new shipment fragments in memory for one month. At month-end,
`Today.warehouse_close` captures the actual warehouse invoices, observed volumes and verified membership before
period hooks and checkpoint. Missing dates and opening billed totals, including zero, are separate from later
observations. Membership requires complete coverage and exact agreement with the daily fragments. Held and opening
picks remain separate, and unrated DCs have no invoice link. The existing shipment rows still determine the bills.

The `cost_pool` and `cost_allocation` tables store signed integer haléře for exact cost postings, reversals and
order-line shares. Only `hartland_owner` can use these raw tables among the Hartland roles. The simulator tests
exercise an isolated CSV import backed by an independently approved register. The importer checks signed register
order and verifies per-line shares against the approved weights. `sales_pl` still uses the existing case rates
to display costs. Ordinary builds do not write exact cost rows, and older builds keep their original
inventory identity. Day playback keeps each played route's day, carrier, exact charge, picked milli-case
basis and original line shares in memory before summing the day's costs.

Carrier observations show open charges and match exact played route versions, including zero-cost routes,
to the carrier bills emitted at month-end. A restored or interrupted month reports missing dates and
inherited balances separately from the observed routes. Partial observations cannot support financial postings.

## How it is built

Coding by terminal Claude Code from the plan in `project/hartland/plan/` (Collite's task-tracking repo; the design
corpus is `project/hartland/design/`), phase by phase: **G0–G5** the data, **DOC** the documents, **M0–M5** the
model, **SW** the hartland cluster switch. One branch and one PR per stage (`feat/nh-<stage file stem>`, e.g.
`feat/nh-g0-s0.2-reference`); the PR description is the hand-off; review and Bora's merge gate the next stage.
`master` takes changes through pull requests with the data gate green (and the model gate from M0).

The generator is deterministic: ids are hashes of business keys and every random draw comes from a named stream
seeded from `world.yaml`'s `master_seed`, so the same inputs rebuild the same world, row for row.

On 31 December the generator issues the next calendar year's annual `sales_plan` (version 0). Each row is written
under its target month, so the first written day still controls which months appear. Rolling versions 1–3 are
issued as before. Generator revision 17 adds the annual rows and requires a fresh build before prolonging.

## Licence and attribution

Two licences, split by what the files are. [`LICENSE-DATA.md`](LICENSE-DATA.md) has the details and the notice to keep.

- **MIT** ([`LICENSE`](LICENSE)) covers everything in this repo except the OSM extract. That includes the generator,
  the model, the agents, the scripts, the configuration, the answer key and the rendered documents in
  `data/documents/`.
- **ODbL 1.0** ([Open Database License](https://opendatacommons.org/licenses/odbl/1-0/)) covers the OpenStreetMap
  extract and every database built from it:
  - **The extract:** `data/reference/osm-stores.csv`, `osm-horeca.csv`, `osm-context.csv` and
    `osm/okres-boundaries.geojson`, © OpenStreetMap contributors, <https://www.openstreetmap.org/copyright>. Extracted
    on 2026-10-31 between 14:00 and 14:05 UTC through `overpass-api.de`: 12 207 stores, 28 676 HoReCa places,
    14 907 context points, 98 boundaries (each file's time and OSM timestamp: `data/reference/osm/osm-extract.meta`).
  - **The generated world:** every CSV build, the `hartland` Postgres database and every published dump
    (`hartland-<yyyymmdd>.dump`). It is a Derivative Database of OpenStreetMap, published under the ODbL 1.0 as a
    whole (its individual contents under the DbCL 1.0). If you share it, or a database you made from it, keep the
    notice and share yours under the ODbL too.

The rendered documents and the run-sets' expected rows are Produced Works of that database. They are MIT, with the
OpenStreetMap notice beside them, and the database they came from is the published dump. Facts from other public
sources (ČSÚ's population and wage tables, and others) are attributed in `data/reference/SOURCES.md` by the stage
that adds them.
