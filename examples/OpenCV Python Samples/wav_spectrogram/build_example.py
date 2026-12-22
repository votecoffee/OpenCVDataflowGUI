"""Build the pneumatic-drill spectrogram replay from its bundled WAV."""

from pathlib import Path

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
TITLE = "Read a pneumatic drill spectrogram"
PURPOSE = "Find four drill starts on a time-frequency image and inspect a calibrated spectral bin."


def build():
    graph = Graph()
    graph.bind_project_dir(HERE)
    graph.example_note = ExampleNote(TITLE, PURPOSE)
    registry = builtin_registry()

    def add(kind, key, title, xy, *, inputs=(), outputs=(), description="", **parameters):
        block = registry.create(kind, block_id=key, parameters=parameters)
        block.name, block.position = title, list(xy)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        block.description = description
        graph.add(block)
        return block

    try:
        note = add(
            "layout.comment", "credit", "Purpose and recording credit", (0, -250),
            description=PURPOSE + " Pneumatic drill 103b - Start 4, ldezem, CC0. "
            "Adapted from OpenCV's audio spectrogram tutorial (Apache-2.0).",
        )
        note.node_size = "large"
        add(
            "input.wav_spectrogram", "spectrogram", "Read four recorded drill starts", (0, 0),
            outputs=("image", "decibels", "report"), path="assets/drill.wav",
            maximum_frequency_hz=4000.0, display_min_dbfs=-75.0,
            description="Time increases to the right. Frequency increases towards the top.",
        ).preview_output = "image"
        add(
            "cv.sample_pixel", "probe", "Read the bin at 6.400 s and 234.375 Hz", (365, 240),
            inputs=("image",), outputs=("value", "sample"), x=398, y=241,
            description="Expect about −14.27 dBFS on the saved WAV and transform settings.",
        ).thumbnail = False
        add(
            "output.filmstrip_image", "filmstrip", "Show the color spectrogram in results", (365, 0),
            inputs=("image",), outputs=("image",),
        )
        graph.connect("spectrogram", "decibels", "probe", "image")
        graph.connect("spectrogram", "image", "filmstrip", "image")
        graph.save(HERE / "project.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build()
