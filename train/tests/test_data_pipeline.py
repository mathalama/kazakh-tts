"""Tests for KazakhTTS2 multipart extraction, analysis, preparation, and disk datasets."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

from ktts.data.analyze import analyze_kazakhtts2, discover_kazakhtts2, save_report
from ktts.data.dataset import AudioSegmentDataset, UtteranceDataset, load_manifest
from ktts.data.download import extract_multipart_targz
from ktts.data.prepare import Alphabet, PrepareConfig, normalize_loudness, prepare_kazakhtts2


def _make_sine_with_silence(
    sr: int = 22050,
    speech_sec: float = 1.2,
    lead_sec: float = 0.25,
    trail_sec: float = 0.25,
    freq: float = 440.0,
    amp: float = 0.15,
) -> np.ndarray:
    t = np.arange(int(sr * speech_sec), dtype=np.float32) / sr
    speech = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    lead = np.zeros(int(sr * lead_sec), dtype=np.float32)
    trail = np.zeros(int(sr * trail_sec), dtype=np.float32)
    return np.concatenate([lead, speech, trail])


def _build_synthetic_kazakhtts2(root: Path) -> Path:
    base = root / "ISSAI_KazakhTTS2"
    texts = [
        "Сәлем, әлем!",
        "Бүгін ауа райы өте жақсы.",
        "Қазақстан — үлкен ел.",
        "Бұл сынақ сөйлемі №1.",
        "Алматы мен Астана қалалары.",
        "Кітап оқу пайдалы іс.",
        "Қазақ тілі өте бай.",
    ]
    for spk in ("F1", "F2"):
        audio_dir = base / spk / "News" / "Audio"
        txt_dir = base / spk / "News" / "Transcripts"
        audio_dir.mkdir(parents=True, exist_ok=True)
        txt_dir.mkdir(parents=True, exist_ok=True)
        for i, txt in enumerate(texts):
            wav = _make_sine_with_silence(freq=300.0 + 40.0 * i)
            sf.write(str(audio_dir / f"utt_{i:03d}.wav"), wav, 22050, subtype="PCM_16")
            (txt_dir / f"utt_{i:03d}.txt").write_text(txt, encoding="utf-8")

    # Add defective entries under F1
    f1_audio = base / "F1" / "News" / "Audio"
    f1_txt = base / "F1" / "News" / "Transcripts"
    sf.write(str(f1_audio / "orphan.wav"), _make_sine_with_silence(), 22050, subtype="PCM_16")
    (f1_txt / "empty_txt.txt").write_text("   ", encoding="utf-8")
    sf.write(str(f1_audio / "empty_txt.wav"), _make_sine_with_silence(), 22050, subtype="PCM_16")
    (f1_txt / "disfluency.txt").write_text("Кіші (көк) көкбұлақ.", encoding="utf-8")
    sf.write(str(f1_audio / "disfluency.wav"), _make_sine_with_silence(), 22050, subtype="PCM_16")
    (base / "LICENSE.txt").write_text("CC-BY-4.0", encoding="utf-8")
    return root


def test_extract_multipart_targz(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"hello kazakh tts"
        info = tarfile.TarInfo(name="nested/sample.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    raw_bytes = buf.getvalue()
    mid = len(raw_bytes) // 2

    part_a = tmp_path / "archive.tar.gz.partaa"
    part_b = tmp_path / "archive.tar.gz.partab"
    part_a.write_bytes(raw_bytes[:mid])
    part_b.write_bytes(raw_bytes[mid:])

    out_dir = tmp_path / "extracted"
    extract_multipart_targz([part_a, part_b], out_dir, show_progress=False, delete_archives=True)
    assert (out_dir / "nested" / "sample.txt").read_text(encoding="utf-8") == "hello kazakh tts"
    assert not part_a.exists()
    assert not part_b.exists()


def test_analyze_kazakhtts2(tmp_path: Path) -> None:
    raw_root = _build_synthetic_kazakhtts2(tmp_path / "raw")
    entries = discover_kazakhtts2(raw_root)
    assert len(entries) == 17

    report = analyze_kazakhtts2(raw_root, workers=1, show_progress=False)
    assert report["valid_pairs"] == 15
    assert set(report["speakers"].keys()) == {"F1", "F2"}
    assert report["issues"]["counts"]["missing_text"] == 1
    assert report["issues"]["counts"]["empty_text"] == 1
    assert report["edge_silence_ms"]["leading"]["p50"] > 150.0
    assert report["edge_silence_ms"]["trailing"]["p50"] > 150.0
    assert any("LICENSE.txt" in lf["path"] for lf in report["license_files"])
    assert any(row["char"] == "№" for row in report["characters"]["unexpected"])

    json_p, md_p = save_report(report, tmp_path / "reports")
    assert json_p.exists() and md_p.exists()


def test_prepare_and_datasets(tmp_path: Path) -> None:
    raw_root = _build_synthetic_kazakhtts2(tmp_path / "raw")
    processed_dir = tmp_path / "processed"
    manifests_dir = tmp_path / "manifests"

    cfg = PrepareConfig(target_sr=24000, val_ratio=0.17, test_ratio=0.17, seed=7)
    summary = prepare_kazakhtts2(
        raw_dir=raw_root,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        rel_base=tmp_path,
        config=cfg,
        workers=1,
        show_progress=False,
    )
    assert summary["kept_entries"] == 12
    assert summary["dropped_entries"] == 5
    assert summary["dropped_by_reason"] == {
        "bad_chars": 2,
        "disfluency": 1,
        "empty_text": 1,
        "missing_text": 1,
    }
    assert summary["dropped_by_speaker"] == {
        "F1": {"bad_chars": 1, "disfluency": 1, "empty_text": 1, "missing_text": 1},
        "F2": {"bad_chars": 1},
    }
    assert summary["peak_limited_entries"] == 0
    assert summary["alphabet_size"] == 52

    alphabet = Alphabet.load(manifests_dir / "alphabet.json")
    assert len(alphabet.tokens) == 52
    encoded = alphabet.encode("сәлем")
    assert alphabet.unk_id not in encoded
    assert alphabet.decode(encoded) == "сәлем"

    f1_train = manifests_dir / "F1" / "train.jsonl"
    f1_val = manifests_dir / "F1" / "val.jsonl"
    f1_test = manifests_dir / "F1" / "test.jsonl"
    train_recs = load_manifest(f1_train)
    val_recs = load_manifest(f1_val)
    test_recs = load_manifest(f1_test)
    assert len(train_recs) == 4 and len(val_recs) == 1 and len(test_recs) == 1
    assert all(r["sample_rate"] == 24000 for r in train_recs)
    assert all("raw_text" in r and isinstance(r["peak_limited"], bool) for r in train_recs)
    # Silence was trimmed from ~1.7s down to ~1.3s
    assert all(1.1 <= r["duration"] <= 1.45 for r in train_recs)

    seg_ds = AudioSegmentDataset(
        f1_train, segment_samples=24000, data_root=tmp_path, random_crop=True
    )
    seg_item = seg_ds[0]
    assert seg_item["audio"].shape == (24000,)
    assert seg_item["sample_rate"] == 24000

    utt_ds = UtteranceDataset(f1_train, alphabet=alphabet, data_root=tmp_path)
    utt_item = utt_ds[0]
    assert utt_item["audio"].ndim == 1
    assert len(utt_item["token_ids"]) == len(utt_item["text"])


def test_normalize_loudness_peak_limited() -> None:
    # Spiky signal: very low RMS, high crest factor -> hits peak ceiling
    wav = np.zeros(24000, dtype=np.float32)
    wav[1000] = 0.5
    normed, limited = normalize_loudness(wav, target_dbfs=-20.0, peak_ceiling_dbfs=-1.0)
    assert limited is True
    assert np.isclose(np.max(np.abs(normed)), 10.0 ** (-1.0 / 20.0), atol=1e-4)
