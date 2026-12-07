# Hartland document extraction schemas

The six JSON Schema draft 2020-12 files describe the expected extraction payloads in `document_golden`. Each schema identifies its document concept with `x-cn`. A complaint payload holds one or more complaint records because a single letter can raise multiple complaints. The registry and golden payload share the document ID. The generated data loader keeps the sender’s customer link and goldens out of the DocWH source metadata.

Campaign briefs and competitor notes are available for search. They have no extraction schema or golden payload. DOC.3 supplies the fixture slice and the document loader.

Run `just documents-check` to verify the committed corpus against `data/documents/document.csv`. That CSV contains the paths and hashes of published documents and may carry sender names for the Czech text check. DOC.1 supplies the registry header and a separate one-file CI fixture. Use `--dir <documents-directory> --registry <document.csv>` for a working corpus and its generated registry. The check verifies every file's SHA-256 and a deterministic Czech text sample covering 5% of the corpus rounded up. Scans with a readable twin can enter the text sample. Scans without a twin still receive the hash and size checks.
