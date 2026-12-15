"""Replay exact unwrapped encoder readings at their recorded graph cycles."""

from .capture_timing import recorded_json
from .conveyor_tracking import encoder_count
from .core import Port, Result
from .parameter_validation import ValidationError
from .payloads import NO_VALUE
from .replay import ReplaySource


class RecordedEncoderQueries(ReplaySource):
    type_id, title = "input.encoder_query_replay", "Recorded encoder queries"
    category = block_type = "Input"
    subtype = "Files"
    description = "Replay an ordered encoder query log, including cycles with no reading."
    outputs = (Port("value", "integer", required=False), Port("report", "data", required=False))
    flow_primary = ("value",)
    project_path_parameters = ("path",)
    defaults = {"path": "", "repeat": "stop"}
    parameter_choices = {"repeat": ("stop", "loop")}
    parameter_help = {
        "path": "Encoder query JSON. Each cycle is an unwrapped whole count or null for a gap.",
        "repeat": "Stop at the final cycle or loop the log.",
    }
    output_help = {
        "value": "Exact unwrapped count with its own ticket on each populated cycle.",
        "report": "One-based cycle index and whether the recording supplied a reading.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def reset_runtime(self):
        self._sequence = {
            "settings": None,
            "samples": (),
            "cursor": 0,
            "finished": False,
            "current": None,
        }

    def snapshot_runtime(self):
        return self._sequence.copy()

    def restore_runtime(self, snapshot):
        self._sequence = snapshot.copy()

    def copy_runtime_from(self, other):
        self.restore_runtime(other.snapshot_runtime())

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        settings = self.parameters if parameters is None else parameters
        if not isinstance(settings["path"], str):
            raise ValidationError("Choose an encoder query JSON path", "path")
        if "repeat" in self.recipe_bindings:
            raise ValidationError("Repeat is a run setting and cannot be recipe-bound", "repeat")

    @property
    def exhausted(self):
        return (
            self.finite_source
            and self._sequence["finished"]
            and self._sequence["settings"]
            == (self.project_dir, {**self.parameters, **self.last_recipe_parameters})
        )

    def issue_source_ticket(self):
        settings = (self.project_dir, dict(self.parameters))
        if self._sequence["settings"] != settings:
            self.reset_runtime()
            self._sequence["settings"] = settings
        state = self._sequence
        state["current"] = None
        if state["finished"]:
            return None
        if not state["samples"]:
            state["finished"] = True
            name = self.parameters["path"]
            if not name.strip():
                raise ValidationError("Choose an encoder query JSON recording", "path")
            document = recorded_json(name, self.project_dir)
            if (
                not isinstance(document, dict)
                or document.get("schema") != "encoder_query_replay_v1"
            ):
                raise ValidationError("Choose an encoder_query_replay_v1 recording", "path")
            samples = document.get("samples")
            if not isinstance(samples, list) or not samples:
                raise ValidationError("The recording must contain a nonempty samples list", "path")
            for index, value in enumerate(samples, 1):
                if value is not None and (type(value) is not int or encoder_count(value) is None):
                    raise ValidationError(
                        f"Cycle {index} needs a whole encoder count or null", "path"
                    )
            state["samples"] = tuple(samples)
            state["finished"] = False

        index = state["cursor"]
        value = state["samples"][index]
        ticket = super().issue_source_ticket() if value is not None else None
        state["current"] = index + 1, value
        state["cursor"] += 1
        if state["cursor"] == len(state["samples"]):
            if self.finite_source:
                state["finished"] = True
            else:
                state["cursor"] = 0
        return ticket

    def process(self, inputs):
        current = self._sequence["current"]
        if current is None:
            return Result(
                {"value": NO_VALUE, "report": NO_VALUE}, message="Encoder recording complete"
            )
        cycle, value = current
        report = {
            "model": "encoder_query_replay_report_v1",
            "encoder_source": self.id,
            "cycle": cycle,
            "status": "missing_reading" if value is None else "reading",
            "encoder_count": value,
        }
        return Result(
            {"value": NO_VALUE if value is None else value, "report": report},
            message="No recorded encoder query" if value is None else f"Encoder count {value}",
        )
