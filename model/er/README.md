# Hartland entities and relationships

The direct model describes 93 tables and the `return_request` view. Of these
94 entities, 77 have Czech display labels. The remaining 17 are sources for
other queries. Labels do not grant database access.

The 193 direct relations cover the 216 physical foreign keys except for
three cost allocation links, eight placement pilot links, eleven returns
storage links and one scorer-only link. The exact exclusions are in
[the roster tests](tests/er.test.mjs). No general relation to the document
answer key is provided. Keep scorer access separate from demo access.

Run `just verify-model` for direct coverage and regeneration tests. The
generator reads physical keys and direct bindings and preserves the declared
relation names and cardinalities. To inspect its output, use
`python3 scripts/gen_relations.py --output /path/to/new-file.ttrm` outside
the model directory. It requires a new file.

This source layer does not establish a working database reader or permissions.
Use employee codes for identity. There is no single business lookup for all
asset register entries. Recorded campaign purchases and campaign budgets
answer different questions.
