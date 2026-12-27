# Physical bindings

`er2db.ttrm` maps the 94 direct entities and 739 logical attributes to their
physical targets in the Hartland schema. The return request maps to a view,
so its columns have bindings but the view cannot own a physical foreign key.

Run `just check-model` to check the resolved package index and `just load-model`
for strict source loading. Reading through the deployed translator, checking
database access and testing derived queries are separate steps.
