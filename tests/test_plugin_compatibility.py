"""Compatibility checks for trusted plugins and persisted block contracts."""

import copy
import json

import pytest

from opencv_dataflow import assistant_cli
from opencv_dataflow.assistant_api import ProjectSession, block_schema
from opencv_dataflow.block_xml import load_block_xml, save_block_xml
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Block, Graph, Port, Registry, Result
from opencv_dataflow.plugin_contracts import PLUGIN_API_VERSION
from opencv_dataflow.plugins import load_plugin
from opencv_dataflow.toolblock_library import ToolBlockLibrary
from opencv_dataflow.toolblocks import Binding, ToolBlock


class Score(Block):
    type_id = "test.plugin_score"
    plugin_contract_version = 1
    outputs = (Port("score", "number"),)
    defaults = {"gain": 0.3}

    def process(self, inputs):
        return Result({"score": self.parameters["gain"] * 2})


class IncompatibleScore(Score):
    plugin_contract_version = 2

    def __init__(self, **kwargs):
        pytest.fail("An incompatible plugin block must never be constructed")


class LegacyScore(Score):
    plugin_contract_version = None


def registry_for(block_type):
    registry = builtin_registry()
    registry.register(block_type)
    return registry


@pytest.mark.parametrize("version, message", [
    (2, "requires Dataflow plugin API 2"), (True, "must be a positive integer"),
])
def test_plugin_api_checks_precede_registration(tmp_path, version, message):
    path = tmp_path / "plugin.py"
    path.write_text(
        f"DATAFLOW_PLUGIN_API = {version!r}\n"
        "def register(registry):\n"
        "    raise AssertionError('registration ran on an incompatible host')\n",
        encoding="utf-8",
    )
    registry = Registry()
    with pytest.raises(ValueError, match=message):
        load_plugin(path, registry)
    assert not registry.types


def test_invalid_block_contract_does_not_commit_staged_registration(tmp_path):
    path = tmp_path / "bad_plugin.py"
    path.write_text(
        "from opencv_dataflow.core import Block\n"
        f"DATAFLOW_PLUGIN_API = {PLUGIN_API_VERSION}\n"
        "class Good(Block):\n"
        "    type_id = 'test.good'\n"
        "    plugin_contract_version = 1\n"
        "class Bad(Block):\n"
        "    type_id = 'test.bad'\n"
        "    plugin_contract_version = '1'\n"
        "def register(registry):\n"
        "    registry.register(Good)\n"
        "    registry.register(Bad)\n",
        encoding="utf-8",
    )
    registry = Registry()
    with pytest.raises(ValueError, match="test.bad: Plugin contract"):
        load_plugin(path, registry)
    assert not registry.types


def test_saved_plugin_contract_roundtrip_versioning_and_xml(tmp_path):
    registry = registry_for(Score)
    graph = Graph()
    block = graph.add(Score(block_id="score"))
    path = tmp_path / "inspection.json"
    graph.save(path)
    with ProjectSession.open(path, registry) as session:
        info = session.inspect()
        assert info["project"]["schema_revision"] == 2
        assert info["project"]["blocks"][0]["plugin_contract"] == 1
        assert info["validation"]["valid"]
        session.graph.run()
        assert session.graph.blocks[block.id].last_result.outputs["score"] == pytest.approx(0.6)
    assert block_schema(Score.type_id, registry)["plugin_contract"] == 1
    with ProjectSession(registry, directory=tmp_path) as fresh:
        fresh.apply([{"op": "add", "type": Score.type_id, "id": "versioned-score"}])
        assert fresh.inspect()["project"]["schema_revision"] == 2

    legacy = copy.deepcopy(graph.to_dict())
    legacy["schema_revision"] = 1
    del legacy["blocks"][0]["plugin_contract"]
    reopened = Graph.from_dict(legacy, registry)
    assert reopened.to_dict()["blocks"][0]["plugin_contract"] == 1
    reopened.close()
    assert Graph().to_dict()["schema_revision"] == 1

    preset = tmp_path / "score.test.plugin_score.xml"
    save_block_xml(block, preset)
    assert 'project_revision="2"' in preset.read_text(encoding="utf-8")
    newer = registry_for(IncompatibleScore)
    with pytest.raises(ValueError, match="requires contract 1; .* contract 2"):
        load_block_xml(graph, block.id, preset, newer)
    assert graph.blocks[block.id] is block
    assert load_block_xml(graph, block.id, preset, registry).plugin_contract_version == 1
    graph.close()


def test_nested_and_library_contracts_preflight_before_any_block_runs(tmp_path):
    class Unrelated(Block):
        type_id = "test.preflight_unrelated"

        def __init__(self, **kwargs):
            pytest.fail("Preflight must fail before constructing even an earlier root block")

    original = registry_for(Score)
    root = Graph()
    first = Block(block_id="first")
    root.add(first)
    child_graph = Graph()
    child = child_graph.add(Score(block_id="scoring"))
    wrapper = ToolBlock(child_graph, {}, {"score": Binding(child.id, "score")}, block_id="review")
    root.add(wrapper)
    data = root.to_dict()
    data["blocks"][0]["type"] = Unrelated.type_id
    assert data["schema_revision"] == 2
    assert data["blocks"][1]["toolblock"]["graph"]["schema_revision"] == 2
    newer = registry_for(IncompatibleScore)
    newer.register(Unrelated)
    with pytest.raises(ValueError, match="Job / review / scoring: Incompatible plugin contract"):
        Graph.from_dict(data, newer)
    with pytest.raises(ValueError, match="requires contract 1; .* declares no contract"):
        Graph.from_dict(data, registry_for(LegacyScore))
    with pytest.raises(ValueError, match="Load its plugin first"):
        Graph.from_dict(data, builtin_registry())
    invalid = copy.deepcopy(data)
    invalid["blocks"][1]["toolblock"]["graph"]["blocks"][0]["plugin_contract"] = True
    with pytest.raises(ValueError, match="scoring: Saved plugin contract must be a positive int"):
        Graph.from_dict(invalid, newer)

    library = ToolBlockLibrary(tmp_path / "library")
    entry = library.publish("Inspection review", wrapper, original)
    destination = Graph()
    with pytest.raises(ValueError, match="scoring: Incompatible plugin contract"):
        library.insert(entry, newer, destination)
    assert not destination.blocks
    root.close()


def test_cli_reports_plugin_api_and_validates_registered_contract(tmp_path, capsys):
    assert assistant_cli.main(["info"]) == 0
    assert '"plugin_api_version": 1' in capsys.readouterr().out
    provider = tmp_path / "example.py"
    provider.write_text(
        "from opencv_dataflow.core import Block\n"
        "DATAFLOW_PLUGIN_API = 1\n"
        "class Score(Block):\n"
        "    type_id = 'test.plugin_score'\n"
        "    plugin_contract_version = 2\n"
        "    def __init__(self, **kwargs):\n"
        "        raise AssertionError('Provider constructor should not run')\n"
        "def register(registry):\n"
        "    registry.register(Score)\n",
        encoding="utf-8",
    )
    graph = Graph()
    graph.add(Score(block_id="scoring"))
    path = tmp_path / "inspection.json"
    graph.save(path)
    assert assistant_cli.main(["--plugin", str(provider), "validate", str(path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"] and "Incompatible plugin contract" in result["error"]["message"]
    graph.close()
