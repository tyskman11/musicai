"""Songaufbau fuer die Erzeugung (reine Rechenlogik, ohne KI-Pakete).

MusicGen sieht nur ein ~30-s-Fenster und kennt keinen Songaufbau: mit einem einzigen Prompt entsteht eine gleichfoermige Flaeche ohne
Aufbau und Drop. Dieses Modul plant deshalb Abschnitte (Intro, Build-up, Drop, Breakdown, Outro) in ganzen Takten, liefert je Abschnitt
einen eigenen Prompt-Baustein und einen Pegelverlauf, damit Spannung und Entladung auch hoerbar werden.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# Positive Formulierungen: T5-Textencoder verstehen Verneinungen ("no kick") schlecht und tragen das genannte Wort eher in den Klang.
# name: (Prompt-Baustein, Pegel am Anfang in dB, Pegel am Ende in dB)
SECTIONS: dict[str, tuple[str, float, float]] = {
    "intro": ("soft intro, atmospheric pads, light percussion, open hi-hats", -6.0, -4.0),
    "build": ("build-up, rising snare roll, rising tension, riser sweep, increasing energy", -5.0, 0.0),
    "drop": ("drop, powerful kick drum, driving bassline, energetic lead melody, full energy", 0.0, 0.0),
    "break": ("breakdown, emotional piano melody, soft pads, calm atmosphere", -6.0, -5.0),
    "outro": ("outro, calm pads, sparse drums, slowly fading out", -3.0, -14.0),
}
# Vorlagen als (Abschnitt, Gewicht). FULL in Takten eines vollstaendigen Songs: Intro 8, Build 8, Drop 16, Break 8, Build 8, Drop 16, Outro 8.
FULL = (("intro", 8), ("build", 8), ("drop", 16), ("break", 8), ("build", 8), ("drop", 16), ("outro", 8))
SHORT = (("drop", 1),)
MEDIUM = (("build", 1), ("drop", 3))
COMPACT = (("intro", 1), ("build", 1), ("drop", 3), ("outro", 1))
STANDARD = (("intro", 1), ("build", 1), ("drop", 2), ("break", 1), ("outro", 1))
DEFAULT_BPM = 140.0       # nur fuer die Planung, wenn kein Tempo bekannt ist


@dataclass(frozen=True)
class Section:
    name: str
    bars: int
    start_bar: int
    prompt: str
    gain_in: float
    gain_out: float

    @property
    def end_bar(self) -> int: return self.start_bar + self.bars


def bar_seconds(bpm: float, beats_per_bar: int = 4) -> float:
    if bpm <= 0: raise ValueError("BPM muss groesser als 0 sein.")
    return 60.0 / bpm * beats_per_bar


def _template(total_bars: int) -> tuple[tuple[str, int], ...]:
    if total_bars < 8: return SHORT
    if total_bars < 16: return MEDIUM
    if total_bars < 32: return COMPACT
    if total_bars < 56: return STANDARD
    return FULL


def _allocate(weights: list[int], total: int) -> list[int]:
    """Verteilt `total` Takte proportional auf die Gewichte (Summe exakt, jedes Gewicht mindestens 1 Takt, soweit moeglich)."""
    base = sum(weights); raw = [w * total / base for w in weights]
    bars = [max(1, int(r)) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - int(raw[i]), reverse=True)
    i = 0
    while sum(bars) < total:
        bars[order[i % len(order)]] += 1; i += 1
    while sum(bars) > total:
        k = max(range(len(bars)), key=lambda x: bars[x])
        if bars[k] <= 1: break
        bars[k] -= 1
    return bars


def plan_sections(seconds: float, bpm: float | None) -> list[Section]:
    """Abschnittsplan fuer ein Stueck der gewuenschten Laenge in ganzen Takten (Summe = Laenge, auf den Takt gerundet)."""
    bar = bar_seconds(bpm or DEFAULT_BPM)
    total = max(1, int(round(seconds / bar)))
    template = _template(total)
    bars = _allocate([w for _, w in template], total)
    out, start = [], 0
    for (name, _), n in zip(template, bars):
        text, gain_in, gain_out = SECTIONS[name]
        out.append(Section(name, n, start, text, gain_in, gain_out)); start += n
    return out


def single_section(seconds: float, bpm: float | None) -> list[Section]:
    """Ein durchgehender Abschnitt ohne Aufbau (structure=false): kein Zusatz-Prompt, kein Pegelverlauf."""
    bar = bar_seconds(bpm or DEFAULT_BPM)
    return [Section("flat", max(1, int(round(seconds / bar))), 0, "", 0.0, 0.0)]


def gain_envelope(sections: list[Section], bar_samples: int, n_samples: int, sample_rate: int) -> np.ndarray:
    """Linearer Pegelfaktor je Sample aus den dB-Verlaeufen der Abschnitte, an den Grenzen kurz geglaettet (keine Klicks)."""
    env_db = np.zeros(n_samples, dtype=np.float32)
    for s in sections:
        a, b = s.start_bar * bar_samples, min(n_samples, s.end_bar * bar_samples)
        if a >= n_samples or b <= a: continue
        env_db[a:b] = np.linspace(s.gain_in, s.gain_out, b - a, dtype=np.float32)
    if sections and sections[-1].end_bar * bar_samples < n_samples: env_db[sections[-1].end_bar * bar_samples:] = sections[-1].gain_out
    win = max(1, int(0.05 * sample_rate))
    if n_samples > win:
        kernel = np.ones(win, dtype=np.float32) / win
        env_db = np.convolve(np.pad(env_db, (win // 2, win - win // 2 - 1), mode="edge"), kernel, mode="valid")
    return np.power(10.0, env_db / 20.0).astype(np.float32)


def master(audio: np.ndarray, sample_rate: int, target_rms: float = 0.22, ceiling: float = 0.97) -> np.ndarray:
    """Einheitliche Lautheit und weicher Begrenzer. Gemessen wird am lauten Teil (Drops), damit leise Abschnitte leise bleiben."""
    if len(audio) == 0: return audio
    block = max(1, int(0.5 * sample_rate))
    rms = np.array([float(np.sqrt(np.mean(audio[i:i + block] ** 2))) for i in range(0, len(audio), block)])
    loud = float(np.percentile(rms, 90)) or 1e-6
    out = audio * (target_rms / loud)
    knee = 0.85                                       # darunter unveraendert; nur seltene Spitzen darueber werden weich bis zur Decke gefuehrt
    mag = np.abs(out)
    soft = knee + (ceiling - knee) * np.tanh((mag - knee) / (ceiling - knee))
    return np.where(mag > knee, np.sign(out) * soft, out).astype(np.float32)


def strip_bpm(caption: str) -> str:
    """Entfernt eine "NNN bpm"-Angabe aus einer Caption (wenn das Zieltempo explizit gesetzt ist)."""
    return re.sub(r",?\s*\d+(?:\.\d+)?\s*bpm", "", caption, flags=re.IGNORECASE).strip(", ")
