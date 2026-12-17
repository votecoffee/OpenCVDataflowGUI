# Python plugin compatibility

Use two version declarations when a plugin needs compatibility checks at
load time and when an inspection reopens.

| Declaration | What it protects |
| --- | --- |
| `DATAFLOW_PLUGIN_API = 1` in the plugin module | The host API the plugin registers against. The host checks it before calling `register(registry)`. |
| `plugin_contract_version = 1` on a `Block` subclass | The saved settings, connector meanings, payloads and trained assets for that block type. The project records this integer for each opted-in block. |

Set both declarations when publishing a new plugin. Keep the block's `type_id`
and contract number for compatible changes. Increase the contract number
when an older saved configuration cannot safely run with the new block.
A package release number can change without changing either compatibility
number.

The desktop editor and headless loader check recorded block contracts before
constructing tools, including inside ToolBlocks and per-part inspections.
A mismatch identifies the block and the required and available contract.
Load the compatible plugin implementation, or open the job with its previous
plugin before preparing a migration.

Unversioned plugins and previously saved jobs can still load. Save a job with
a versioned block to record its contract. Plugin contracts use project schema
revision 2, including block XML presets and nested ToolBlock library revisions.
Projects with no recorded contracts still save at revision 1. A host that
only supports revision 1 rejects a revision 2 job.

Use `opencv-dataflow-api info` to see `plugin_api_version`, or use
`opencv-dataflow-api --plugin <trusted.py> describe <type-id>` to see
`plugin_contract`. Loading an explicitly selected Python plugin executes its
imports. Projects record compatibility numbers and type IDs.

See the [block authoring contract](../skills/opencv-dataflow-plugins/references/plugin-contract.md)
and the [custom invert example](../examples/user_tools/custom_invert/README.md).
