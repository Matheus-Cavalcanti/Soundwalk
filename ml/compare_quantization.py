import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from ahead import CLASSES, CLIP_SECONDS, ORIGINAL_CLASSES, SAMPLE_RATE, pcm_bytes, read_splits
from features import INPUT_SHAPE, load_split, logmel
from train import metrics


def calibration_windows(data, records, seed, class_count):
    # Recreate the class-balanced inputs and gain variation used for the int8 export.
    seconds = np.arange(0, CLIP_SECONDS, 2)
    labels = np.repeat([label for _, label in records], len(seconds))
    gains = np.random.default_rng(seed).uniform(-6, 6, (len(records), len(seconds)))
    sampler = np.random.default_rng(seed)
    inputs = []
    for category in range(class_count):
        indices = np.flatnonzero(labels == category)
        for index in sampler.choice(indices, min(32, len(indices)), replace=False):
            clip, window = divmod(index, len(seconds))
            name, _ = records[clip]
            samples = np.frombuffer(pcm_bytes(str(data / name)), dtype="<i2")
            pcm = samples.reshape(-1, SAMPLE_RATE)[seconds[window]].astype(np.float32) / 32768
            inputs.append(logmel(pcm, gains[clip, window])[None])
    return inputs


def convert(model, mode, calibration):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if mode == "float16_weights":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif mode == "int16x8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: ([window] for window in calibration)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
        converter.inference_input_type = tf.int16
        converter.inference_output_type = tf.int16
    return converter.convert()


def predict(model, windows):
    interpreter = tf.lite.Interpreter(model_content=model, num_threads=2)
    batch_size = 128
    input_tensor, = interpreter.get_input_details()
    interpreter.resize_tensor_input(input_tensor["index"], (batch_size, *INPUT_SHAPE), strict=True)
    interpreter.allocate_tensors()
    input_tensor, = interpreter.get_input_details()
    output_tensor, = interpreter.get_output_details()
    dtype = input_tensor["dtype"]
    integral = np.issubdtype(dtype, np.integer)
    if integral:
        input_scale, input_zero = input_tensor["quantization"]
        output_scale, output_zero = output_tensor["quantization"]
        bounds = np.iinfo(dtype)
    scores = []
    for start in range(0, len(windows), batch_size):
        batch = windows[start:start + batch_size]
        count = len(batch)
        if count < batch_size:
            batch = np.pad(batch, ((0, batch_size - count), (0, 0), (0, 0), (0, 0)))
        if integral:
            batch = np.clip(np.rint(batch / input_scale) + input_zero, bounds.min, bounds.max).astype(dtype)
        interpreter.set_tensor(input_tensor["index"], batch)
        interpreter.invoke()
        output = interpreter.get_tensor(output_tensor["index"])[:count].astype(np.float32)
        if integral:
            output = (output - output_zero) * output_scale
        scores.append(output)
    return np.concatenate(scores)


def original_labels(data):
    with (data / "ahead_ds_testing.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {row["files"]: next(label for label in ORIGINAL_CLASSES if row[label] == "1")
                for row in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser(description="Compara a precisão numérica do modelo Soundwalk no PC")
    parser.add_argument("--data", type=Path, default=Path("data/ahead"))
    parser.add_argument("--results", type=Path, default=Path("results/ahead"))
    parser.add_argument("--out", type=Path, help="pasta dos resultados da comparação")
    args = parser.parse_args()
    report = json.loads((args.results / "metrics.json").read_text(encoding="utf-8"))
    name = report["selected_by_validation_int8_f1"]
    classes = tuple(report["class_order"])
    if classes not in (CLASSES, ORIGINAL_CLASSES):
        raise ValueError("A ordem dos rótulos não corresponde aos esquemas de 8 ou 14 classes")
    keep_speech = classes == ORIGINAL_CLASSES
    out = args.out or Path("results/quantizacao14" if keep_speech else "results/quantizacao")
    count_field = "correct_label" if keep_speech else "correct_environment"
    group_field = "by_original_label" if keep_speech else "environment_by_original_label"
    seed = report["seed"]
    records = read_splits(args.data, report["limit_per_class_per_split"], seed, keep_speech=keep_speech)
    calibration = calibration_windows(args.data, records["training"], seed, len(classes))
    test, targets = load_split(args.data, records["testing"], np.arange(CLIP_SECONDS))
    test_labels = original_labels(args.data)
    source_labels = np.array([test_labels[filename] for filename, _ in records["testing"]])
    windows = test.reshape(-1, *INPUT_SHAPE)
    model = tf.keras.models.load_model(args.results / f"{name}.keras", compile=False)
    out.mkdir(parents=True, exist_ok=True)

    comparisons = {}
    errors = {}
    for mode in ("int8", "float32", "float16_weights", "int16x8"):
        try:
            if mode == "int8":
                model_bytes = (args.results / f"{name}.tflite").read_bytes()
            else:
                model_bytes = convert(model, mode, calibration)
                (out / f"{name}_{mode}.tflite").write_bytes(model_bytes)
            scores = predict(model_bytes, windows)
        except (tf.errors.OpError, ValueError, RuntimeError) as error:
            if mode in ("int8", "float32"):
                raise
            errors[mode] = str(error)
            print(f"{mode} · falha: {error}", flush=True)
            continue

        predicted_clip = scores.reshape(len(targets), CLIP_SECONDS, -1).mean(axis=1).argmax(axis=1)
        counts = {}
        for label in ORIGINAL_CLASSES:
            group = source_labels == label
            counts[label] = {"clips": int(group.sum()),
                             count_field: int(np.sum(predicted_clip[group] == targets[group]))}
        comparisons[mode] = {
            "model_bytes": len(model_bytes),
            **metrics(scores, targets, classes),
            group_field: counts,
        }
        print(f"{mode} · {len(model_bytes)} B · macro-F1 {comparisons[mode]['macro_f1']:.5f}", flush=True)

    result = {"model": name, "revision": report["revision"], "class_order": classes,
              "test_clips": len(targets), "calibration_windows": len(calibration),
              "comparison": comparisons, "errors": errors}
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
