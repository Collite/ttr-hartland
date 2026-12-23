# model — the New Hartland TTR model

One flat `package hartland` (modeler.toml `[packages]`), one schema handle `hartland` = the Postgres DB `hartland`,
schema `hartland` (contracts §8), Czech only (NH-D8). The design is `project/hartland/design/07-model.md`; the layers
arrive phase by phase:

| Folder | Kind | Phase |
|---|---|---|
| `db/` | `model db schema hartland` — every table and view of `data/inventory.yaml`, imported from `schema.sql` | M0 |
| `er/` | `model er` — entities, relations, the stacked queries, the row rules | M1 |
| `md/` | `model md` — the conformed dimensions and cubelets | M2 |
| `lexicon/cs/` | `model lexicon locale cs` — terms, value labels, the member word lists (seeded at M0) | M0 · M3 |
| `binding/` | `er2db` · `md2db` · `cn` | M1 · M2 · M4 |
| `cn/` | `model cn` — the conceptual package | M4 |
| `layouts/` | the Golem's layouts | M5 |
| `tests/` | the model suites (`just verify-model`) | M0 → |

`connections.toml` — the one connection descriptor `pg-hartland` (CZK, cs). Not a TTR-M construct: a repo-level
descriptor the cluster's readers consume.

**Verify:** `just verify-model` (the suites, no database) · `just check-model` (generated/resolved-packages.json is
current) · `just ddl-drift` (schema.sql ⇄ `db/`) · `just load-model` (the metadata service's loader, strict). The
verbs borrow a built ttr-core checkout at toolchain.lock's ref: `TTR_CORE` (default `../tatrman`).

**Changing a table** (contracts §1): edit `data/inventory.yaml` → `just ddl` → the `db/` file by hand → `just
ddl-drift` clean, in one PR.

## Offline profile projection

The profile builder accepts a trusted external policy and a private input directory. It creates a new standalone
project and a separate manifest, without connecting to a service:

```sh
python3 scripts/business_package.py --policy POLICY INPUT PROJECT MANIFEST
```

Replace the arguments with paths. The policy and both destination parents must be outside any Git repository;
`PROJECT` and `MANIFEST` must not exist, overlap each other or the input, or traverse symbolic links. The policy must
be an ordinary non-link file outside the input and both destinations. Keep the policy and outputs private.

The JSON policy has exactly four fields: `input` and `output` map canonical relative POSIX file paths to lowercase
SHA-256 strings; `counts` maps each declaration kind to a positive integer; and `declarations` is a sorted, unique
list of `kind.name` identities. Output paths must be input paths. The trust boundary is the policy: an operator must
review and protect it independently before supplying it. The builder validates the complete input file and directory
inventory and hashes; selects the named declarations and approved metadata; checks identities, counts and output
hashes; and writes a deterministic manifest from the bytes and identities it actually verified. It refuses unsafe
paths, links, special files, drift, ambiguous declarations, invalid policies and destination collisions. A refusal
prints a fixed diagnostic and leaves no project or manifest.

The builder is an offline projection tool for this constrained declaration format, not a general model parser,
semantic authorization system or serving admission check. Strict model loading and independent review remain separate.
The canonical full `model/db` and `data/ddl/schema.sql` remain the inputs for private DDL parity.

Its tests use self-contained synthetic data and need no policy or private input:

```sh
python3 -m unittest discover -s scripts/tests -p test_business_package.py
```
