# Hartland document extraction schemas

The six JSON Schema draft 2020-12 files describe the expected extraction payloads in `document_golden`. Each schema identifies its document concept with `x-cn`. A complaint payload holds one or more complaint records because a single letter can raise multiple complaints. The registry and golden payload share the document ID. The generated data loader keeps the sender’s customer link and goldens out of the DocWH source metadata.

Campaign briefs and competitor notes are available for search. They have no extraction schema or golden payload. DOC.3 supplies the fixture slice and the document loader.

Run `just documents-check --dir <documents-directory> --registry <document.csv>` to verify the corpus against its CSV registry. The check verifies every file's SHA-256 and a deterministic Czech text sample covering 5% of the corpus rounded up. Scans with a readable twin can enter the text sample. Scans without a twin still receive the hash and size checks.
