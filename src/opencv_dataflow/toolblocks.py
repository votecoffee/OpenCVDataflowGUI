"""Reusable graphs implementing the same Block contract as individual tools."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .core import Block, Connection, Graph, Result
from .graphics_layers import RESULT_GRAPHICS
from .outcomes import rejected_inputs
from .parameter_validation import ValidationError
from .payloads import NO_VALUE, ValuePacket, compatible
from .project_schema import TOOLBLOCK_VERSION, require_toolblock_version


@dataclass(frozen=True)
class Binding:
    block: str
    port: str


class ToolBlock(Block):
    outcome_passthrough = True
    per_packet_outcomes = True
    preserve_image_sets = True
    type_id, title, category = "core.toolblock", "ToolBlock", "ToolBlocks"
    block_type, subtype = "ToolBlocks", "Reusable"

    @property
    def buffered_stream(self):
        return self.graph.buffered_stream

    @property
    def pending_output(self):
        return self.graph.pending_output

    @property
    def pending_tickets(self):
        return self.graph.pending_tickets

    @property
    def stream_inputs(self):
        return tuple(p.name for p in self.inputs if p.kind in ("image", "any"))

    @property
    def poll_without_input(self):
        return any(
            getattr(block, "queue_boundary", False) or getattr(block, "poll_without_input", False)
            for block in self.graph.blocks.values()
        )

    @property
    def queue_inputs(self):
        mappings = {}
        for name, binding in self.input_bindings.items():
            child = self.graph.blocks[binding.block]
            if getattr(child, "queue_boundary", False) and binding.port == "image":
                mappings[name] = child
            elif isinstance(child, ToolBlock) and binding.port in child.queue_inputs:
                mappings[name] = child.queue_inputs[binding.port]
        return mappings

    @property
    def tolerates_unavailable_inputs(self):
        return any(
            getattr(b, "tolerates_unavailable_inputs", False) for b in self.graph.blocks.values()
        )

    @property
    def accept_events(self):
        return bool(self.input_bindings) and all(
            getattr(self.graph.blocks[b.block], "accept_events", False)
            for b in self.input_bindings.values()
        )

    @property
    def flow_primary(self):
        return tuple(
            name
            for name, binding in self.output_bindings.items()
            if binding.port
            in getattr(self.graph.blocks[binding.block], "flow_primary", (binding.port,))
        )

    def __init__(self, graph, input_bindings, output_bindings, **kwargs):
        self.graph = graph
        self.input_bindings = dict(input_bindings)
        self.output_bindings = dict(output_bindings)
        self.inputs, self.outputs = self.validate_interface()
        super().__init__(**kwargs)

    def validate_interface(self):
        ports = []
        for direction, bindings in (
            ("inputs", self.input_bindings),
            ("outputs", self.output_bindings),
        ):
            declared = []
            for name, binding in bindings.items():
                if not isinstance(name, str) or not name.strip() or name != name.strip():
                    raise ValueError("Public terminal names must be nonempty and trimmed")
                block = self.graph.blocks.get(binding.block)
                internal_ports = () if block is None else (
                    block.inputs if direction == "inputs" else block.execution_outputs
                )
                port = next((p for p in internal_ports if p.name == binding.port), None)
                if port is None:
                    raise ValueError(
                        f"Public {direction[:-1]} '{name}' has a missing internal port"
                    )
                if direction == "inputs" and any(
                    c.target == binding.block and c.input == binding.port
                    for c in self.graph.connections
                ):
                    raise ValueError(f"Public input '{name}' is also connected internally")
                declared.append(replace(port, name=name))
            if direction == "inputs" and len(set(bindings.values())) != len(bindings):
                raise ValueError("An internal input can have only one public binding")
            ports.append(tuple(declared))
        self.graph.ordered()
        return tuple(ports)

    def clear_result(self, preserve_history=False):
        super().clear_result(preserve_history=preserve_history)
        if preserve_history and "reject_failed" in self.input_failure_policies.values():
            return
        self.graph.clear_results(preserve_history=preserve_history)

    def reset_runtime(self):
        self._queued_public_events = {}
        self.graph.invalidate()

    def copy_runtime_from(self, other):
        self.graph.copy_runtime_from(other.graph)

    def process(self, inputs):
        if self.validate_interface() != (self.inputs, self.outputs):
            raise ValueError("ToolBlock interface changed; update its public terminals")
        injected = {
            (b.block, b.port): ValuePacket(inputs[name], self.input_payloads.get(name, {}))
            for name, b in self.input_bindings.items()
            if name in inputs
        }
        events = getattr(self, "_queued_public_events", {})
        self._queued_public_events = {}
        for name, packets in events.items():
            self.queue_inputs[name].preloaded_events.extend(
                packet for packet in packets if not rejected_inputs(self, {name: packet})
            )
        self.graph._inherit_graphics_from(self)
        self.graph.run(
            self._cancelled, injected,
            filmstrip_capture=getattr(self, "_filmstrip_capture", None),
            end_of_input=getattr(self, "end_of_input", False),
        )
        children = list(self.graph.processing_blocks())
        unavailable = [b for b in children if b.state in ("error", "skipped")]
        if unavailable:
            message = "; ".join(f"{b.name}: {b.error}" for b in unavailable)
            errors = [b for b in unavailable if b.state == "error"]
            if errors and all(b.error_kind == "invalid" for b in errors):
                raise ValidationError(message)
            raise RuntimeError(message)
        outputs = {
            name: self.graph.blocks[b.block].last_result.outputs[b.port]
            if self.graph.blocks[b.block].current_emissions.get(b.port)
            else NO_VALUE
            for name, b in self.output_bindings.items()
        }
        scores = [
            b.last_result.score
            for b in children
            if b.state != "inactive" and b.last_result and b.last_result.score is not None
        ]
        graphics = (
            {
                f"{b.name} [{b.id[:8]}] / {key}": image
                for b in children
                if b.state != "inactive"
                for key, image in b.last_graphics.items()
            }
            if self.capture_graphics
            else {}
        )
        return Result(
            outputs,
            graphics,
            passed=all(b.state in ("pass", "waiting", "inactive") for b in children),
            score=min(scores) if scores else None,
            message=f"{len(children)} tools · {sum(b.state == 'fail' for b in children)} fail",
            payloads={
                name: self.graph.blocks[b.block].last_result.payloads.get(b.port, {})
                if self.graph.blocks[b.block].current_emissions.get(b.port)
                else {}
                for name, b in self.output_bindings.items()
            },
            emissions={
                name: self.graph.blocks[b.block].last_result.emissions.get(b.port, [])
                if self.graph.blocks[b.block].current_emissions.get(b.port)
                else []
                for name, b in self.output_bindings.items()
            },
        )

    def close(self):
        self.graph.close()

    def update_interface(self, inputs, outputs, parent, owner=None):
        """Rename/remap terminals atomically; preserve the meaning of existing wires."""
        candidate = copy.copy(self)
        candidate.input_bindings, candidate.output_bindings = dict(inputs), dict(outputs)
        candidate.inputs, candidate.outputs = candidate.validate_interface()

        def mapped(name, old, new):
            if name in new and new[name] == old[name]:
                return name
            replacement = next((n for n, binding in new.items() if binding == old[name]), None)
            if replacement is None:
                raise ValueError(f"Disconnect public terminal '{name}' before removing its binding")
            return replacement

        connections = []
        for c in parent.connections:
            output = (
                mapped(c.output, self.output_bindings, outputs)
                if c.source == self.id and c.output in self.output_bindings
                else c.output
            )
            input = mapped(c.input, self.input_bindings, inputs) if c.target == self.id else c.input
            source = candidate if c.source == self.id else parent.blocks[c.source]
            target = candidate if c.target == self.id else parent.blocks[c.target]
            out = next(p for p in source.output_ports if p.name == output)
            inp = next(p for p in target.inputs if p.name == input)
            if not compatible(out.kind, inp.kind):
                raise ValueError("Updated interface would break a connected port type")
            connections.append(Connection(c.source, output, c.target, input))
        if owner is not None:
            if owner.graph is not parent:
                raise ValueError("ToolBlock owner does not contain the parent graph")
            owner_inputs = {
                n: Binding(self.id, mapped(b.port, self.input_bindings, inputs))
                if b.block == self.id
                else b
                for n, b in owner.input_bindings.items()
            }
            owner_outputs = {
                n: Binding(self.id, mapped(b.port, self.output_bindings, outputs))
                if b.block == self.id
                else b
                for n, b in owner.output_bindings.items()
            }
            parent_copy = Graph()
            parent_copy.blocks = {**parent.blocks, self.id: candidate}
            parent_copy.connections = connections
            owner_copy = copy.copy(owner)
            owner_copy.graph = parent_copy
            owner_copy.input_bindings, owner_copy.output_bindings = owner_inputs, owner_outputs
            owner_copy.validate_interface()
            owner.input_bindings, owner.output_bindings = owner_inputs, owner_outputs
        self.input_failure_policies = {
            new_name: self.input_failure_policies[old_name]
            for new_name, binding in inputs.items()
            for old_name, old_binding in self.input_bindings.items()
            if binding == old_binding and old_name in self.input_failure_policies
        }
        self.input_bindings, self.output_bindings = dict(inputs), dict(outputs)
        self.inputs, self.outputs = candidate.inputs, candidate.outputs
        self.exposed_inputs = list(inputs)
        exposed_graphics = RESULT_GRAPHICS in self.exposed_outputs
        self.exposed_outputs = list(outputs)
        if exposed_graphics and RESULT_GRAPHICS not in self.exposed_outputs:
            self.exposed_outputs.append(RESULT_GRAPHICS)
        if self.preview_output not in outputs:
            self.preview_output = ""
        parent.connections = connections
        parent.invalidate()

    def copy_results_from(self, other):
        super().copy_results_from(other)
        for key, block in self.graph.blocks.items():
            block.copy_results_from(other.graph.blocks[key])

    def definition(self, include_recipes=True):
        self.validate_interface()
        return {
            "block_type": self.block_type,
            "subtype": self.subtype,
            "toolblock_version": TOOLBLOCK_VERSION,
            "name": self.name,
            **({"description": self.description} if self.description else {}),
            **({"documentation": self.documentation} if self.documentation else {}),
            "graph": self.graph.to_dict(include_recipes=include_recipes),
            "inputs": {n: asdict(b) for n, b in self.input_bindings.items()},
            "outputs": {n: asdict(b) for n, b in self.output_bindings.items()},
            **(
                {"input_failure_policies": self.input_failure_policies}
                if self.input_failure_policies
                else {}
            ),
        }

    def serialize_extra(self):
        return {"toolblock": self.definition(include_recipes=False)}

    @classmethod
    def from_definition(cls, data, registry, depth=0, **kwargs):
        require_toolblock_version(data)
        graph = Graph.from_dict(copy.deepcopy(data["graph"]), registry, depth)
        block = cls(
            graph,
            {n: Binding(**b) for n, b in data["inputs"].items()},
            {n: Binding(**b) for n, b in data["outputs"].items()},
            **kwargs,
        )
        block.name = data["name"]
        block.description = data.get("description", "")
        block.documentation = data.get("documentation", "")
        block.block_type = data.get("block_type", "ToolBlocks")
        block.subtype = data.get("subtype", "Reusable")
        block.input_failure_policies = copy.deepcopy(data.get("input_failure_policies", {}))
        block.validate_parameters()
        return block

    def export(self, path):
        path = Path(path)
        content = json.dumps(self.definition(), indent=2, allow_nan=False) + "\n"
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def read(cls, path, registry):
        return cls.from_definition(json.loads(Path(path).read_text(encoding="utf-8")), registry)


def encapsulate(graph, selected, name, registry, owner=None):
    """Atomically replace selected nodes with an independent embedded graph.

    Preserve crossing wires, expose unbound inputs and terminal output ports.
    Collapsing arbitrary nonconvex selections can introduce a cycle; reject it.
    """
    selected = set(selected)
    if not selected or not selected <= graph.blocks.keys():
        raise ValueError("Select at least one node")
    if not name.strip():
        raise ValueError("ToolBlock name cannot be empty")
    if owner is not None and owner.graph is not graph:
        raise ValueError("ToolBlock owner does not contain this graph")
    data = graph.to_dict()
    inner_data = {
        "schema_version": data["schema_version"],
        "schema_revision": data["schema_revision"],
        "blocks": [b for b in data["blocks"] if b["id"] in selected],
        "connections": [
            c for c in data["connections"] if c["source"] in selected and c["target"] in selected
        ],
        "groups": [g for g in graph.groups if set(g["members"]) <= selected],
    }
    inner = Graph.from_dict(copy.deepcopy(inner_data), registry, project_dir=graph.project_dir)
    ins, outs = {}, {}
    input_names, output_names = {}, {}

    def public_name(block, port, bindings):
        base = re.sub(r"[^a-zA-Z0-9_]+", "_", f"{block.name}_{port}").strip("_")
        candidate, suffix = base, 2
        while candidate in bindings:
            candidate = f"{base}_{suffix}"
            suffix += 1
        return candidate

    for block in inner.blocks.values():
        for port in block.inputs:
            if not any(c.target == block.id and c.input == port.name for c in inner.connections):
                terminal = public_name(block, port.name, ins)
                ins[terminal] = Binding(block.id, port.name)
                input_names[block.id, port.name] = terminal
        for port in block.execution_outputs:
            crosses = any(
                c.source == block.id and c.output == port.name and c.target not in selected
                for c in graph.connections
            )
            if owner is not None:
                crosses = crosses or Binding(block.id, port.name) in owner.output_bindings.values()
            consumed = any(
                c.source == block.id and c.output == port.name for c in inner.connections
            )
            if crosses or not consumed:
                terminal = public_name(block, port.name, outs)
                outs[terminal] = Binding(block.id, port.name)
                output_names[block.id, port.name] = terminal
    composite = ToolBlock(inner, ins, outs)
    composite.name = name.strip()
    composite.position = list(next(iter(inner.blocks.values())).position)
    replacements = []
    for c in graph.connections:
        if c.source in selected and c.target in selected:
            continue
        replacements.append(
            Connection(
                composite.id if c.source in selected else c.source,
                output_names[c.source, c.output] if c.source in selected else c.output,
                composite.id if c.target in selected else c.target,
                input_names[c.target, c.input] if c.target in selected else c.input,
            )
        )
    candidate = Graph()
    candidate.project_dir = graph.project_dir
    candidate.blocks = {k: b for k, b in graph.blocks.items() if k not in selected}
    candidate.add(composite)
    candidate.connections = replacements
    candidate.ordered()
    if owner is not None:
        inputs = {
            n: Binding(composite.id, input_names[b.block, b.port]) if b.block in selected else b
            for n, b in owner.input_bindings.items()
        }
        outputs = {
            n: Binding(composite.id, output_names[b.block, b.port]) if b.block in selected else b
            for n, b in owner.output_bindings.items()
        }
        shadow = copy.copy(owner)
        shadow.graph, shadow.input_bindings, shadow.output_bindings = candidate, inputs, outputs
        shadow.validate_interface()
        owner.input_bindings, owner.output_bindings = inputs, outputs
    graph.blocks, graph.connections = candidate.blocks, replacements
    graph.groups = [
        {**g, "members": [m for m in g["members"] if m not in selected]}
        for g in graph.groups
        if any(m not in selected for m in g["members"])
    ]
    graph.invalidate()
    return composite
