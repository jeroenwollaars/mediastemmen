# /// script
# requires-python = ">=3.10"
# dependencies = ["sherpa-onnx>=1.12", "numpy>=2"]
# ///
"""Stemafdrukken van Kamerleden, bewindspersonen en mensen met een publieke rol in de media, gemaakt uit
openbaar geluid: debatten van de Tweede Kamer (fragmenten.tsv) en podcasts en uitzendingen (media.tsv).

    uv run mediastemmen.py maak                      # alle afdrukken -> mediastemmen.npz
    uv run mediastemmen.py maak --naam "Rob Jetten"  # alleen wie je noemt
    uv run mediastemmen.py maak --bron kamer          # alleen uit de Kamer
    uv run mediastemmen.py vergelijk opname.mp3 --van 63 --tot 95

Nodig: uv (of Python met sherpa-onnx en numpy) en ffmpeg.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"  # CAM++, Apache 2.0
MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/" + MODEL
RATE = 16000

SKIP_S = 6      # het tijdvak begint op een HLS-grens van 3,84 s, en een beurt opent vaak met de voorzitter
TAIL_S = 3      # aan het eind valt de voorzitter of de volgende spreker al in
MAX_S = 40      # meer geluid per fragment maakt de afdruk niet beter
AGREE = 0.6     # een fragment dat minder lijkt op de andere van dezelfde persoon, is iemand anders
THRESHOLD = 0.80  # vanaf hier herkend (bij podcasts en tv: daaronder zaten fouten)
MARGIN = 0.1      # en zoveel voor op de volgende kandidaat

TK_HOST = re.compile(r"^livestreaming\.[a-z0-9-]+\.tweedekamer\.nl$")


def model_path() -> Path:
    path = HERE / "models" / MODEL
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print(f"Model ophalen: {MODEL_URL}", file=sys.stderr)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def extractor():
    import sherpa_onnx
    return sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model_path()), num_threads=2))


def embed(ex, audio: np.ndarray) -> np.ndarray:
    s = ex.create_stream()
    s.accept_waveform(RATE, audio)
    s.input_finished()
    v = np.array(ex.compute(s), dtype=np.float32)
    return v / np.linalg.norm(v)


def audio_url(stream_url: str, start: datetime, end: datetime) -> str | None:
    """Het archiefgeluid van een stuk debat. De Kamer geeft het als HLS, op te vragen per tijdvak (UTC)."""
    u = urlparse(stream_url)
    parts = [x for x in u.path.split("/") if x]
    if u.scheme != "https" or not TK_HOST.match(u.hostname or "") or len(parts) < 2:
        return None
    t = lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"https://{u.hostname}/{parts[0]}/{parts[1]}/audio/prog_index.m3u8?start={t(start)}&end={t(end)}"


def load(src: str, start: float | None = None, end: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-to", str(end)]
    cmd += ["-i", src, "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True, timeout=300).stdout
    return np.frombuffer(raw, dtype=np.float32)


def fragment(ex, row: dict) -> np.ndarray | None:
    start = datetime.fromisoformat(row["start"]).replace(tzinfo=timezone.utc, microsecond=0)
    length = min(float(row["duur"]), SKIP_S + MAX_S + TAIL_S)
    url = audio_url(row["stream_url"], start, start + timedelta(seconds=math.ceil(length) + 1))
    if url is None:
        return None
    audio = load(url)
    end = min(len(audio) / RATE, length + 4) - TAIL_S  # het tijdvak kan tot 3,84 s te vroeg beginnen
    if end - SKIP_S < 10:
        return None
    return embed(ex, audio[int(SKIP_S * RATE):int(end * RATE)])


def media_fragments(ex, rows: list[dict]) -> dict[str, list]:
    """Afdrukken uit podcasts en uitzendingen: per aflevering het geluid één keer ophalen, dan per
    persoon de beurten (spans, in seconden) die bij die stem horen."""
    got: dict[str, list] = {}
    by_url: dict[str, list] = {}
    for r in rows:
        by_url.setdefault(r["audio_url"], []).append(r)
    for i, (url, mine) in enumerate(by_url.items(), 1):
        print(f"  aflevering {i}/{len(by_url)}: {mine[0]['podcast']} {mine[0]['datum']}", file=sys.stderr)
        try:
            audio = load(url)
        except subprocess.SubprocessError as e:
            print(f"  geluid niet op te halen: {str(e)[:100]}", file=sys.stderr)
            continue
        length, expected = len(audio) / RATE, float(mine[0]["duur"])
        if abs(length - expected) > 2 + 0.02 * expected:
            # De uitgever heeft er andere reclame in gezet: de tijden kloppen niet meer.
            print(f"  andere lengte ({length:.0f} s, verwacht {expected:.0f} s), overgeslagen", file=sys.stderr)
            continue
        for r in mine:
            spans = [tuple(map(float, s.split("-"))) for s in r["spans"].split(";") if s]
            vs = [embed(ex, audio[int(a * RATE):int(b * RATE)]) for a, b in spans]
            c = np.mean(vs, axis=0)
            got.setdefault(r["naam"], []).append(c / np.linalg.norm(c))
    return got


def make(args) -> None:
    def read(name: str) -> list[dict]:
        path = HERE / name
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as f:
            return [r for r in csv.DictReader(f, delimiter="\t") if not args.naam or r["naam"] in args.naam]
    kamer = read("fragmenten.tsv") if args.bron in ("alles", "kamer") else []
    media = read("media.tsv") if args.bron in ("alles", "media") else []
    if not kamer and not media:
        sys.exit("Niemand gevonden met die naam in fragmenten.tsv of media.tsv.")
    ex = extractor()
    got = media_fragments(ex, media) if media else {}
    for r in kamer:
        try:
            v = fragment(ex, r)
        except subprocess.SubprocessError as e:
            print(f"  {r['naam']}: {str(e)[:100]}", file=sys.stderr)
            v = None
        if v is not None:
            got.setdefault(r["naam"], []).append(v)
    names, vectors = [], []
    for name in sorted({r["naam"] for r in kamer + media}):
        got_ = got.get(name, [])
        if len(got_) >= 2:  # fragmenten moeten op elkaar lijken
            vs = np.array(got_)
            agree = [float(np.mean([vs[i] @ vs[j] for j in range(len(vs)) if j != i])) for i in range(len(vs))]
            got_ = [v for v, a in zip(got_, agree) if a >= AGREE]
        if not got_:
            print(f"– {name}: geen bruikbaar geluid", file=sys.stderr)
            continue
        c = np.mean(got_, axis=0)
        names.append(name)
        vectors.append(c / np.linalg.norm(c))
        print(f"✓ {name}: {len(got_)} fragment(en)", file=sys.stderr)
    out = Path(args.uit)
    np.savez(out, names=np.array(names), vectors=np.array(vectors, dtype=np.float32), model=MODEL)
    print(f"{len(names)} stemmen in {out}")


def compare(args) -> None:
    data = np.load(args.afdrukken)
    names, vectors = list(data["names"]), data["vectors"]
    audio = load(args.opname, args.van, args.tot)
    if len(audio) < RATE * 3:
        sys.exit("Te weinig geluid: neem minstens een paar seconden van één stem.")
    scores = vectors @ embed(extractor(), audio)
    order = np.argsort(-scores)
    for i in order[:args.top]:
        print(f"{scores[i]:.2f}  {names[i]}")
    best, second = scores[order[0]], scores[order[1]] if len(order) > 1 else -1.0
    if best >= THRESHOLD and best - second >= MARGIN:
        print(f"\nHerkend: {names[order[0]]}")
    else:
        print(f"\nNiet herkend (drempel {THRESHOLD}, voorsprong {MARGIN}).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("maak", help="maak de afdrukken uit het Kamergeluid")
    p.add_argument("--naam", action="append", help="alleen deze persoon (mag vaker)")
    p.add_argument("--bron", choices=["alles", "kamer", "media"], default="alles",
                   help="kamer: alleen de Kamer (fragmenten.tsv); media: alleen podcasts en tv (media.tsv)")
    p.add_argument("--uit", default="mediastemmen.npz")
    p = sub.add_parser("vergelijk", help="wie is deze stem? Geef een stuk waarin één persoon praat")
    p.add_argument("opname")
    p.add_argument("--van", type=float, help="begin in seconden")
    p.add_argument("--tot", type=float, help="eind in seconden")
    p.add_argument("--afdrukken", default="mediastemmen.npz")
    p.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    make(args) if args.cmd == "maak" else compare(args)


if __name__ == "__main__":
    main()
