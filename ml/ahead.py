import argparse
import csv
import random
import shutil
import time
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen


REVISION = "94adb0dffac774dd7c728c0fa8199813ddac3cc2"
REPOSITORY = f"https://huggingface.co/datasets/hzhongresearch/ahead_ds/resolve/{REVISION}"
SPLITS = ("training", "validation", "testing")
CLASSES = (
    "cocktail_party", "interfering_speakers", "in_traffic", "in_vehicle",
    "music", "quiet_indoors", "reverberant_environment", "wind_turbulence",
)
SCENE_FOR_LABEL = {label: label for label in CLASSES}
SCENE_FOR_LABEL.update({f"speech_in_{label.removeprefix('in_')}": label for label in CLASSES[2:]})
ORIGINAL_CLASSES = tuple(SCENE_FOR_LABEL)
EXPECTED_COUNTS = (6980, 1001, 1987)
SAMPLE_RATE = 16000
CLIP_SECONDS = 10


def read_splits(root, limit=None, seed=42, *, keep_speech=False):
    classes = ORIGINAL_CLASSES if keep_speech else CLASSES
    class_ids = {label: index for index, label in enumerate(classes)}
    splits = {}
    seen = set()
    rng = random.Random(seed)
    for split, expected_count in zip(SPLITS, EXPECTED_COUNTS):
        groups = {label: [] for label in classes}
        manifest = root / f"ahead_ds_{split}.csv"
        # utf-8-sig accepts manifests with or without a byte-order mark.
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if set(rows.fieldnames or ()) != SCENE_FOR_LABEL.keys() | {"files"}:
                raise ValueError(f"Colunas inesperadas em {manifest}")
            count = 0
            for row in rows:
                name = row["files"]
                if Path(name).name != name or not name.endswith(".wav") or name in seen:
                    raise ValueError(f"Nome inválido ou duplicado em {manifest}: {name}")
                seen.add(name)
                active = [label for label in SCENE_FOR_LABEL if row[label] == "1"]
                if len(active) != 1 or any(row[label] not in ("0", "1") for label in SCENE_FOR_LABEL):
                    raise ValueError(f"Rótulo fora do formato one-hot: {name}")
                scene = active[0] if keep_speech else SCENE_FOR_LABEL[active[0]]
                groups[scene].append((name, class_ids[scene]))
                count += 1
        if count != expected_count:
            raise ValueError(f"{manifest}: esperados {expected_count} clipes, encontrados {count}")
        splits[split] = [
            item
            for group in groups.values()
            for item in (rng.sample(group, min(limit, len(group))) if limit else group)
        ]
    return splits


def pcm_bytes(source):
    with wave.open(source, "rb") as wav:
        size = SAMPLE_RATE * CLIP_SECONDS
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (
            1, 2, SAMPLE_RATE, size,
        ):
            raise ValueError("Esperado WAV mono, PCM16, 16 kHz, 10 segundos")
        pcm = wav.readframes(size)
        if len(pcm) != size * 2:
            raise ValueError("Arquivo WAV truncado")
        return pcm


def download(destination):
    if destination.exists():
        return
    url = f"{REPOSITORY}/{quote(destination.name)}"
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=20) as response, temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
                if destination.suffix == ".wav":
                    pcm_bytes(str(temporary))
                temporary.replace(destination)
                return
            except (URLError, TimeoutError, wave.Error, EOFError, ValueError) as error:
                if attempt == 2:
                    raise RuntimeError(f"Falha ao baixar {destination.name}: {error}") from error
                time.sleep(2 ** attempt)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Baixa e verifica os splits oficiais da AHEAD-DS")
    parser.add_argument("--data", type=Path, default=Path("data/ahead"))
    parser.add_argument("--limit", type=int, help="máximo de clipes por cena e split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-speech", action="store_true", help="preserva os 14 rótulos originais")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit deve ser positivo")

    args.data.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        download(args.data / f"ahead_ds_{split}.csv")
    classes = ORIGINAL_CLASSES if args.keep_speech else CLASSES
    splits = read_splits(args.data, args.limit, args.seed, keep_speech=args.keep_speech)
    for split, records in splits.items():
        counts = Counter(classes[label] for _, label in records)
        print(f"{split}: {len(records)} clipes · {dict(counts)}", flush=True)
    if args.metadata_only:
        return
    filenames = [name for records in splits.values() for name, _ in records]
    with ThreadPoolExecutor(max_workers=12) as workers:
        for downloaded, _ in enumerate(workers.map(download, (args.data / name for name in filenames)), 1):
            if downloaded % 100 == 0 or downloaded == len(filenames):
                print(f"{downloaded}/{len(filenames)} WAVs disponíveis", flush=True)


if __name__ == "__main__":
    main()
