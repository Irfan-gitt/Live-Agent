"""Download verified speech models once into the project's ignored data directory."""

import hashlib
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2] / "data" / "voice"
ASR = ROOT / "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"
TTS = ROOT / "vits-piper-en_US-lessac-medium"


def download(folder, release, digest):
    if folder.is_dir():
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/{release}/{folder.name}.tar.bz2"
    print(f"Downloading {folder.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        archive = Path(temp) / "model.tar.bz2"
        checksum = hashlib.sha256()
        with urlopen(url, timeout=90) as response, archive.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                checksum.update(chunk)
                output.write(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {folder.name}")
        with tarfile.open(archive) as package:
            package.extractall(temp, filter="data")
        (Path(temp) / folder.name).rename(folder)


def load_models():
    import sherpa_onnx as sherpa

    if not ASR.is_dir() or not TTS.is_dir():
        raise RuntimeError(
            "Run python -m resturant.voice.models before starting the voice server."
        )
    recognizer = sherpa.OnlineRecognizer.from_transducer(
        tokens=str(ASR / "tokens.txt"),
        encoder=str(ASR / "encoder.onnx"),
        decoder=str(ASR / "decoder.onnx"),
        joiner=str(ASR / "joiner.onnx"),
        num_threads=2,
    )
    voice = sherpa.OfflineTtsVitsModelConfig(
        model=str(TTS / "en_US-lessac-medium.onnx"),
        tokens=str(TTS / "tokens.txt"),
        data_dir=str(TTS / "espeak-ng-data"),
    )
    speaker = sherpa.OfflineTts(
        sherpa.OfflineTtsConfig(
            model=sherpa.OfflineTtsModelConfig(vits=voice, num_threads=2)
        )
    )
    return recognizer, speaker


if __name__ == "__main__":
    download(
        ASR,
        "asr-models",
        "c8676e5ff9ac2a85296e53ee0fd4d5fb1db6770e7a7647166eeafe349ade6834",
    )
    download(
        TTS,
        "tts-models",
        "9e3febfacf0abf4270172d2958bcec246032b7e88efc2720840cc80c93de334e",
    )
