import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from ahead import CLASSES, CLIP_SECONDS, REVISION, SAMPLE_RATE, read_splits
from features import INPUT_SHAPE, load_split, logmel


MODELS = ("linear", "cnn", "ds_cnn")


def build_model(name):
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=INPUT_SHAPE)
    if name == "linear":
        x = layers.AveragePooling2D((INPUT_SHAPE[0], 1))(inputs)
        x = layers.Flatten()(x)
    else:
        x = layers.AveragePooling2D(2)(inputs)
        x = layers.Conv2D(12, 3, 2, padding="same", activation="relu")(x)
        for filters in (24, 32):
            if name == "ds_cnn":
                x = layers.DepthwiseConv2D(3, 2, padding="same", activation="relu")(x)
                x = layers.Conv2D(filters, 1, activation="relu")(x)
            else:
                x = layers.Conv2D(filters, 3, 2, padding="same", activation="relu")(x)
        x = layers.GlobalAveragePooling2D()(x)
    logits = layers.Dense(len(CLASSES))(x)
    model = tf.keras.Model(inputs, logits, name=name)
    model.compile(optimizer="adam", loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    return model


def calibrate_and_convert(model, train, labels, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for category in range(len(CLASSES)):
        indices = np.flatnonzero(labels == category)
        selected.extend(rng.choice(indices, min(32, len(indices)), replace=False))

    def representative():
        for index in selected:
            yield [train[index:index + 1]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def quantized_interpreter(model_bytes):
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    input_tensor, = interpreter.get_input_details()
    output_tensor, = interpreter.get_output_details()
    if input_tensor["dtype"] != np.int8 or output_tensor["dtype"] != np.int8:
        raise ValueError("O modelo exportado precisa de entrada e saída int8")
    if tuple(input_tensor["shape"]) != (1, *INPUT_SHAPE):
        raise ValueError(f"Forma inesperada na entrada int8: {input_tensor['shape']}")
    if any(np.issubdtype(tensor["dtype"], np.floating) for tensor in interpreter.get_tensor_details()):
        raise ValueError("O modelo exportado contém tensores de ponto flutuante")
    return interpreter, input_tensor, output_tensor


def quantize(window, tensor):
    scale, zero = tensor["quantization"]
    return np.clip(np.rint(window / scale) + zero, -128, 127).astype(np.int8)


def int8_logits(model_bytes, windows):
    interpreter, input_tensor, output_tensor = quantized_interpreter(model_bytes)
    output_scale, output_zero = output_tensor["quantization"]
    logits = np.empty((len(windows), len(CLASSES)), dtype=np.float32)
    for index, window in enumerate(windows):
        interpreter.set_tensor(input_tensor["index"], quantize(window, input_tensor)[None])
        interpreter.invoke()
        output = interpreter.get_tensor(output_tensor["index"])[0].astype(np.float32)
        logits[index] = (output - output_zero) * output_scale
    return logits


def metrics(logits, labels):
    categories = list(range(len(CLASSES)))
    scores = logits.reshape(len(labels), -1, len(CLASSES))
    predicted = scores.mean(axis=1).argmax(axis=1)
    window_targets = np.repeat(labels, scores.shape[1])
    per_class = f1_score(labels, predicted, labels=categories, average=None, zero_division=0)
    return {
        "clips": len(labels),
        "accuracy": accuracy_score(labels, predicted),
        "macro_f1": float(per_class.mean()),
        "f1_by_class": dict(zip(CLASSES, per_class.tolist())),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=categories).tolist(),
        "window_macro_f1_against_clip_labels": f1_score(
            window_targets, logits.argmax(axis=1), labels=categories, average="macro", zero_division=0,
        ),
    }


def write_reference(destination, model_bytes):
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    signal = 0.18 * np.sin(2 * np.pi * 500 * time) + 0.06 * np.sin(2 * np.pi * 1330 * time)
    pcm = np.rint(32768 * signal).astype("<i2")
    features = logmel(pcm.astype(np.float32) / 32768)
    interpreter, input_tensor, output_tensor = quantized_interpreter(model_bytes)
    quantized = quantize(features, input_tensor)[None]
    interpreter.set_tensor(input_tensor["index"], quantized)
    interpreter.invoke()
    np.savez(destination, pcm=pcm, logmel=features, input_int8=quantized,
             output_int8=interpreter.get_tensor(output_tensor["index"]),
             input_scale=input_tensor["quantization"][0], input_zero=input_tensor["quantization"][1],
             output_scale=output_tensor["quantization"][0], output_zero=output_tensor["quantization"][1])


def main():
    parser = argparse.ArgumentParser(description="Compara modelos leves para o Soundwalk")
    parser.add_argument("--data", type=Path, default=Path("data/ahead"))
    parser.add_argument("--out", type=Path, default=Path("results/ahead"))
    parser.add_argument("--limit", type=int, help="máximo de clipes por cena e split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--epochs e --limit devem ser positivos")

    args.out.mkdir(parents=True, exist_ok=True)
    records = read_splits(args.data, args.limit, args.seed)
    # Use five windows per training clip and all ten for validation and test.
    train_seconds = np.arange(0, CLIP_SECONDS, 2)
    eval_seconds = np.arange(CLIP_SECONDS)
    train, train_labels = load_split(args.data, records["training"], train_seconds,
                                     np.random.default_rng(args.seed))
    validation, val_labels = load_split(args.data, records["validation"], eval_seconds)
    train_inputs = train.reshape(-1, *INPUT_SHAPE)
    train_targets = np.repeat(train_labels, len(train_seconds))
    val_inputs = validation.reshape(-1, *INPUT_SHAPE)
    val_targets = np.repeat(val_labels, len(eval_seconds))
    class_counts = np.bincount(train_targets, minlength=len(CLASSES))
    class_weights = dict(enumerate((len(train_targets) / (len(CLASSES) * class_counts)).tolist()))

    comparisons = {}
    for name in MODELS:
        tf.keras.utils.set_random_seed(args.seed)
        model = build_model(name)
        model.fit(train_inputs, train_targets, batch_size=64, epochs=args.epochs,
                  validation_data=(val_inputs, val_targets), class_weight=class_weights, verbose=2,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

        model.save(args.out / f"{name}.keras")
        quantized = calibrate_and_convert(model, train_inputs, train_targets, args.seed)
        (args.out / f"{name}.tflite").write_bytes(quantized)
        comparisons[name] = {
            "parameters": model.count_params(),
            "tflite_bytes": len(quantized),
            "val_float": metrics(model.predict(val_inputs, batch_size=128, verbose=0), val_labels),
            "val_int8": metrics(int8_logits(quantized, val_inputs), val_labels),
        }
        print(f"{name} · macro-F1 int8 na validação: {comparisons[name]['val_int8']['macro_f1']:.3f}",
              flush=True)

    winner = max(MODELS, key=lambda name: (comparisons[name]["val_int8"]["macro_f1"],
                                           -comparisons[name]["tflite_bytes"]))
    test, test_labels = load_split(args.data, records["testing"], eval_seconds)
    test_inputs = test.reshape(-1, *INPUT_SHAPE)
    model = tf.keras.models.load_model(args.out / f"{winner}.keras", compile=False)
    quantized = (args.out / f"{winner}.tflite").read_bytes()
    report = {
        "revision": REVISION,
        "seed": args.seed,
        "limit_per_class_per_split": args.limit,
        "epochs_max": args.epochs,
        "class_order": CLASSES,
        "validation": comparisons,
        "selected_by_validation_int8_f1": winner,
        "test_float": metrics(model.predict(test_inputs, batch_size=128, verbose=0), test_labels),
        "test_int8": metrics(int8_logits(quantized, test_inputs), test_labels),
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_reference(args.out / "reference.npz", quantized)
    print(f"{winner} · macro-F1 int8 no teste: {report['test_int8']['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
