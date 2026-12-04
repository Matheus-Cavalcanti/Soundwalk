import argparse
import json
from pathlib import Path

import numpy as np

from ahead import CLASSES, ORIGINAL_CLASSES, SAMPLE_RATE
from features import FFT_LENGTH, FILTERBANK, FLOOR_DB, FRAME_STEP, INPUT_SHAPE, WINDOW, WINDOW_GAIN


def format_array(declaration, values):
    rows = ["    " + ", ".join(values[index:index + 12]) + ","
            for index in range(0, len(values), 12)]
    return f"{declaration} = {{\n" + "\n".join(rows) + "\n};\n"


def float_literal(value):
    return float(value).hex() + "f"


def log_mel_constants(pcm):
    first_bins = []
    offsets = [0]
    weights = []
    for band in FILTERBANK.T:
        bins = np.flatnonzero(band)
        first_bins.append(str(bins[0]))
        weights.extend(float_literal(value) for value in band[bins[0]:bins[-1] + 1])
        offsets.append(len(weights))

    return [
        f"static constexpr unsigned kFftLength = {FFT_LENGTH};\n",
        f"static constexpr unsigned kFrameStep = {FRAME_STEP};\n",
        f"static constexpr float kFloorDb = {float_literal(FLOOR_DB)};\n",
        f"static constexpr float kInvWindowGain = {float_literal(1 / WINDOW_GAIN)};\n",
        format_array("static constexpr float kWindow[]", [float_literal(value) for value in WINDOW]),
        format_array("static constexpr uint16_t kMelFirstBin[]", first_bins),
        format_array("static constexpr uint16_t kMelOffsets[]", list(map(str, offsets))),
        format_array("static constexpr float kMelWeights[]", weights),
        format_array("static constexpr int16_t kReferencePcm[]", list(map(str, pcm))),
    ]


def main():
    parser = argparse.ArgumentParser(description="Gera os dados do autoteste de inferência embarcada")
    parser.add_argument("--results", type=Path, default=Path("results/ahead"))
    parser.add_argument("--out", type=Path, default=Path("build/soundwalk-model/model_data.h"))
    args = parser.parse_args()

    metrics = json.loads((args.results / "metrics.json").read_text(encoding="utf-8"))
    name = metrics["selected_by_validation_int8_f1"]
    labels = tuple(metrics["class_order"])
    if (not name.isidentifier() or len(labels) != len(set(labels))
            or set(labels) not in (set(CLASSES), set(ORIGINAL_CLASSES))):
        raise ValueError("Modelo ou classes inválidas em metrics.json")

    model = (args.results / f"{name}.tflite").read_bytes()
    if model[4:8] != b"TFL3" or len(model) != metrics["validation"][name]["tflite_bytes"]:
        raise ValueError(f"O arquivo {name}.tflite não corresponde a metrics.json")

    with np.load(args.results / "reference.npz", allow_pickle=False) as reference:
        input_values = reference["input_int8"]
        output_values = reference["output_int8"]
        pcm = reference["pcm"]
    input_shape = (1, *INPUT_SHAPE)
    output_shape = (1, len(labels))
    if input_values.dtype != np.int8 or input_values.shape != input_shape:
        raise ValueError(f"Esperado input_int8 com forma {input_shape}")
    if output_values.dtype != np.int8 or output_values.shape != output_shape:
        raise ValueError(f"Esperado output_int8 com forma {output_shape}")
    if pcm.dtype != np.int16 or pcm.shape != (SAMPLE_RATE,):
        raise ValueError(f"Esperado PCM16 mono de referência com {SAMPLE_RATE} amostras")

    header = [
        "#pragma once\n#include <cstdint>\n",
        f"static constexpr char kModelName[] = {json.dumps(name)};\n",
        format_array("alignas(16) static constexpr uint8_t kModelData[]", [f"0x{x:02x}" for x in model]),
        format_array("static constexpr int kInputShape[]", list(map(str, input_shape))),
        format_array("static constexpr int kOutputShape[]", list(map(str, output_shape))),
        format_array("static constexpr int8_t kInputData[]", list(map(str, input_values.ravel()))),
        format_array("static constexpr int8_t kExpectedOutput[]", list(map(str, output_values.ravel()))),
        format_array("static constexpr const char *kClassNames[]", [json.dumps(label) for label in labels]),
        *log_mel_constants(pcm),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(header), encoding="utf-8")
    print(f"{args.out}: {name}.tflite ({len(model)} B), entrada {input_shape}, saída {output_shape}")


if __name__ == "__main__":
    main()
