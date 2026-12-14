"""Musik erzeugen: Stil(e) waehlen und mischen -> LoRA-Adapter gewichtet in MusicGen einrechnen -> Segmente erzeugen und verbinden."""
from __future__ import annotations

import json
import logging
import math
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

import numpy as np

from . import analysis, media, structure
from .config import Config
from .db import Database
from .jobs import Cancelled, JobContext
from .musicgen import load_base, pick_device, require_ai
from .profile import canonical_bpm, get_profile, mix_profiles, normalize_weights
from .train import adapter_dir

glog = logging.getLogger("musicai.generation")
MAX_STYLES, MIN_SHARE = 3, 0.10


def wait_for_comfy(ctx: JobContext, config: Config) -> None:
    """Wartet abbrechbar auf den lokalen ComfyUI-Dienst vor der Erzeugung.

    Die Warteschlange bleibt absichtlich offen statt einen Render-Job bei einem
    gerade startenden ComfyUI fehlschlagen zu lassen. Der sichtbare Jobstatus
    sagt dabei genau, worauf gewartet wird; über "Abbrechen" kann der Nutzer
    jederzeit aussteigen.
    """
    if not bool(config.get("generation", "wait_for_comfy", True)):
        return
    url = str(config.get("generation", "comfy_url", "http://127.0.0.1:8189/system_stats")).strip()
    comfy_path = config.path("generation", "comfy_path", None)
    retry = max(2.0, min(float(config.get("generation", "comfy_retry_seconds", 10)), 60.0))
    # Only the individual HTTP request is bounded. The job keeps retrying
    # until ComfyUI responds or the user cancels it.
    probe_timeout = max(1.0, float(config.get("generation", "comfy_probe_timeout_seconds", 60)))
    first, last_report = True, 0.0
    if comfy_path and not comfy_path.is_dir():
        ctx.log(f"Der konfigurierte lokale ComfyUI-Ordner fehlt: {comfy_path}. Warte trotzdem auf den Dienst unter {url}.", logging.WARNING)
    while True:
        ctx.check()
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "MusicAI/Comfy-Wait"})
            with urllib.request.urlopen(request, timeout=probe_timeout) as response:
                if 200 <= getattr(response, "status", 200) < 300:
                    ctx.check()
                    ctx.log("ComfyUI ist bereit – Erzeugung wird gestartet.")
                    return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            now = time.monotonic()
            if first or now - last_report >= 60:
                ctx.progress(0.01, f"Warte auf ComfyUI unter {url} ({type(error).__name__}); erneuter Versuch in {retry:.0f} s …")
                last_report = now
        first = False
        # Event.wait statt sleep: ein Abbruch reagiert unmittelbar.
        if ctx.cancel_event.wait(retry):
            ctx.check()


def resolve_styles(db: Database, config: Config, weights: dict[str, float], limit_mix: bool = True) -> dict:
    """Stil-Gewichte (slug -> Gewicht) -> normierte Gewichte, geladene Adapter, gemischtes Profil, Warnungen."""
    if not any(float(v) > 0 for v in weights.values()):
        # Ein Stück ganz ohne Stil (Basismodell-Vergleich) ist gültig; create_piece legt es so an.
        return {"weights": {}, "adapters": [], "profile": None, "warnings": []}
    norm = normalize_weights(weights); adapters, profiles, warnings = [], [], []
    if len(norm) > 1 and limit_mix:
        # Viele Stile zu gleichen Teilen heben sich in den Adapter-Deltas fast auf und klingen nach keinem Creator: begrenzen.
        keep = sorted(norm.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_STYLES]
        keep = [(k, v) for k, v in keep if v >= MIN_SHARE] or keep[:1]
        if len(keep) < len(norm):
            total = sum(v for _, v in keep)
            warnings.append(f"Mischung auf die {len(keep)} stärksten Stile begrenzt (höchstens {MAX_STYLES}, mindestens {MIN_SHARE:.0%} Anteil): {', '.join(k for k, _ in keep)}.")
            norm = {k: v / total for k, v in keep}
    if len(norm) > 2 and limit_mix:
        warnings.append(f"{len(norm)} Creator gleichzeitig ausgewählt. Für einen gezielten Stilvergleich zunächst einen Creator verwenden.")
    for slug, weight in norm.items():
        creator = db.one("SELECT * FROM creators WHERE slug=?", (slug,))
        if not creator: raise KeyError(f"Stil nicht gefunden: {slug}")
        profile = get_profile(db, creator["id"])
        if profile: profiles.append((profile, weight))
        else: warnings.append(f"{slug}: kein Profil (Analyse fehlt)")
        folder = adapter_dir(config, slug)
        if (folder / "lora.pt").exists():
            meta = json.loads((folder / "adapter.json").read_text(encoding="utf-8")) if (folder / "adapter.json").exists() else {}
            trained_on, current = meta.get("base_model"), str(config.get("music", "base_model"))
            if trained_on and trained_on != current:
                raise ValueError(f"Der Stil-Adapter von '{slug}' wurde fuer {trained_on} trainiert, eingestellt ist {current} - Adapter und Modell muessen zusammenpassen (neu trainieren oder base_model zurueckstellen).")
            adapters.append((slug, weight, folder))
        else: warnings.append(f"{slug}: kein trainierter Adapter - nur das Profil steuert diesen Anteil")
    return {"weights": norm, "adapters": adapters, "profile": mix_profiles(profiles) if profiles else None, "warnings": warnings}


QUALITY = "high quality studio production, clean mix, punchy sound"      # positiv formuliert: Verneinungen verstehen T5-Textencoder schlecht


def bpm_from_text(text: str) -> float | None:
    """Ein im Prompt genanntes Tempo ("150 bpm") - dient als Zieltempo, wenn keines gesetzt ist."""
    match = re.search(r"\b(\d{2,3})(?:\.\d+)?\s*bpm\b", text or "", flags=re.IGNORECASE)
    return float(match.group(1)) if match and 50 <= float(match.group(1)) <= 220 else None


def build_prompt(user_prompt: str, profile: dict | None, use_profile: bool, section: str = "", bpm: float | None = None) -> str:
    """Baut den MusicGen-Prompt: Wunsch, Abschnitts-Baustein, Qualitaetsanker, Stil-Beschreibung im Trainings-Caption-Format.

    Alles positiv formuliert (keine Verneinungen). Ist ein Zieltempo gesetzt, ersetzt es die BPM-Angabe des Profils, damit Text
    und Takt-Raster nicht widersprechen.
    """
    requested = user_prompt.strip() or "original instrumental music"
    parts = [requested]
    if section: parts.append(section)
    parts.append(QUALITY)
    caption = profile["caption"] if profile and use_profile else ""
    if bpm:
        caption = structure.strip_bpm(caption)
        if f"{round(bpm)} bpm" not in requested.lower(): parts.append(f"{round(bpm)} bpm")
    if caption: parts.append(caption)
    return ", ".join(parts)


def crossfade_join(acc: np.ndarray, new: np.ndarray, overlap: int, fade: int) -> np.ndarray:
    """Haengt new an acc an. Die ersten `overlap` Samples von new rekonstruieren das Ende von acc (Fortsetzungs-Kontext) und werden ueberblendet."""
    overlap = max(0, min(overlap, len(acc), len(new)))
    fade = max(0, min(fade, overlap))
    if fade == 0:
        return np.concatenate([acc, new[overlap:]])
    # The output contains the reconstructed conditioning prefix. Blend its
    # end at the matching time and append only newly generated samples.
    head = acc[:-fade]
    old_tail = acc[-fade:]
    new_head = new[overlap - fade:overlap]
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    return np.concatenate([head, old_tail * (1 - ramp) + new_head * ramp, new[overlap:]])


def generate_audio(ctx: JobContext, model: Any, processor: Any, prompt: str, seconds: float, settings: dict, device: str, seed: int | None) -> np.ndarray:
    import torch
    sr = int(model.config.audio_encoder.sampling_rate)
    frame_rate = float(getattr(model.config.audio_encoder, "frame_rate", 50))
    window = min(30.0, float(settings["max_seconds"]))
    overlap = float(settings["continue_overlap_seconds"])
    fade = float(settings["crossfade_seconds"])
    if not 0 <= fade <= overlap < window:
        raise ValueError("Audiofortsetzung braucht 0 <= Überblendung <= Kontext < Segmentlänge.")
    if seed is not None: torch.manual_seed(seed)
    common = dict(do_sample=True, guidance_scale=float(settings["guidance_scale"]), temperature=float(settings["temperature"]), top_k=int(settings["top_k"]))
    audio = np.zeros(0, dtype=np.float32); segment = 0
    while len(audio) < seconds * sr:
        ctx.check()
        remaining = seconds - len(audio) / sr
        if segment == 0:
            inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)
            new_tokens = math.ceil(min(window, remaining) * frame_rate)
        else:
            context = audio[-int(overlap * sr):]
            inputs = processor(text=[prompt], audio=context, sampling_rate=sr, padding=True, return_tensors="pt").to(device)
            new_tokens = math.ceil(min(window - overlap, remaining) * frame_rate)
        # MusicGen removes the initial codebook delay during decoding.
        # Include those tokens so a 30-second request reaches 30 seconds in
        # one pass instead of launching another full continuation.
        new_tokens += int(model.config.decoder.num_codebooks)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            out = model.generate(**inputs, max_new_tokens=new_tokens, **common)
        chunk = out[0, 0].float().cpu().numpy()
        ctx.check()
        if not np.isfinite(chunk).all():
            raise RuntimeError("MusicGen hat ungültige Audio-Samples erzeugt.")
        previous_length = len(audio)
        audio = chunk if segment == 0 else crossfade_join(audio, chunk, int(overlap * sr), int(fade * sr))
        if len(audio) <= previous_length:
            raise RuntimeError("MusicGen hat keine neue Audiofortsetzung geliefert.")
        segment += 1; ctx.progress(min(len(audio) / (seconds * sr), 0.98), f"Segment {segment}: {len(audio) / sr:.0f} / {seconds:.0f} s")
    return audio[: int(seconds * sr)]


def detect_bpm(audio: np.ndarray, sr: int) -> float:
    """Tempo-Schaetzung eines Ausschnitts (mono); 0.0, wenn zu kurz/nicht bestimmbar."""
    from scipy.signal import resample_poly
    target = 22050
    g = math.gcd(sr, target)
    try: return float(analysis.analyze(resample_poly(audio, target // g, sr // g).astype(np.float32), target)["bpm"])
    except (ValueError, KeyError): return 0.0


def correct_tempo(ctx: JobContext, config: Config, audio: np.ndarray, sr: int, target: float, limit: float = 0.15, tolerance: float = 0.03) -> tuple[np.ndarray, bool]:
    """Gleicht das Tempo eines erzeugten Abschnitts per Zeitdehnung an das Zieltempo an (Tonhoehe bleibt).

    Nur wenn zwei unabhaengige Messungen (erste/zweite Haelfte) uebereinstimmen und die Abweichung klein ist: eine falsche Messung
    wuerde sonst ein richtiges Tempo verfaelschen. Starke Abweichungen werden gemeldet, aber nicht korrigiert (klingt sonst unnatuerlich).
    -> (Audio, wurde_angewendet)
    """
    half = len(audio) // 2
    first, second = (canonical_bpm(detect_bpm(part, sr), target) for part in (audio[:half], audio[half:]))
    if first <= 0 or second <= 0: ctx.log("Tempo nicht bestimmbar - keine Korrektur."); return audio, False
    if abs(math.log(first / second)) > 0.04: ctx.log(f"Tempo-Messungen uneinig ({first:.0f} / {second:.0f} BPM) - keine Korrektur."); return audio, False
    detected = math.sqrt(first * second); ratio = target / detected
    ctx.log(f"Tempo erkannt: {detected:.0f} BPM (Ziel {target:.0f}).")
    if abs(ratio - 1) <= tolerance: return audio, True      # bereits im Ziel: nichts mehr zu tun
    if abs(ratio - 1) > limit:
        ctx.log(f"Tempo weicht stark vom Ziel ab ({detected:.0f} statt {target:.0f} BPM) - nicht korrigiert; anderen Seed oder Prompt mit Tempoangabe probieren.", logging.WARNING)
        return audio, False
    out = media.stretch(config, audio, sr, ratio)
    ctx.log(f"Tempo auf {target:.0f} BPM angeglichen (Faktor {ratio:.3f}).")
    return out, True


def measure(audio: np.ndarray, sr: int) -> dict:
    """Objektive Kennzahlen: Tempo, Dynamikumfang, Energieverlauf (Variationskoeffizient der 2-s-Pegel; Quell-Songs ~0,4-0,55, flache KI-Ausgabe ~0,05)."""
    from scipy.signal import resample_poly
    g = math.gcd(sr, 22050); mono = resample_poly(audio, 22050 // g, sr // g).astype(np.float32)
    feat = analysis.analyze(mono[: 22050 * 240], 22050)
    block = sr * 2; env = [float(np.sqrt(np.mean(audio[i:i + block] ** 2))) for i in range(0, max(len(audio) - block, 1), block)]
    return {"bpm": round(float(feat["bpm"]), 1), "dynamic_range_db": round(float(feat["dynamic_range_db"]), 1),
            "energy_variation": round(float(np.std(env) / max(np.mean(env), 1e-6)), 2) if len(env) > 1 else 0.0}


def _chunk(model: Any, processor: Any, prompt: str, new_seconds: float, settings: dict, device: str, sr: int, context: np.ndarray | None) -> np.ndarray:
    """Ein MusicGen-Aufruf: neues Audio (mit Kontext: einschliesslich rekonstruiertem Kontext am Anfang) als mono float32."""
    import torch
    frame_rate = float(getattr(model.config.audio_encoder, "frame_rate", 50))
    common = dict(do_sample=True, guidance_scale=float(settings["guidance_scale"]), temperature=float(settings["temperature"]), top_k=int(settings["top_k"]))
    if context is None: inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)
    else: inputs = processor(text=[prompt], audio=context, sampling_rate=sr, padding=True, return_tensors="pt").to(device)
    # MusicGen entfernt das Anfangs-Delay der Codebooks beim Dekodieren: diese Tokens zusaetzlich anfordern.
    new_tokens = math.ceil(new_seconds * frame_rate) + int(model.config.decoder.num_codebooks)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        out = model.generate(**inputs, max_new_tokens=new_tokens, **common)
    chunk = out[0, 0].float().cpu().numpy()
    if not np.isfinite(chunk).all(): raise RuntimeError("MusicGen hat ungültige Audio-Samples erzeugt.")
    return chunk


def generate_song(ctx: JobContext, model: Any, processor: Any, config: Config, sections: list, make_prompt: Callable[[Any], str], settings: dict,
                  device: str, seed: int | None, bpm: float | None = None) -> tuple[np.ndarray, int]:
    """Erzeugt ein Stueck abschnittsweise in ganzen Takten. -> (Audio, Samples je Takt).

    Jeder Abschnitt hat seinen eigenen Prompt; Fortsetzungen starten und enden auf Taktgrenzen (Kontext = ganze Takte), damit das
    Raster ueber die Segmente stehen bleibt. Das erste Segment wird bei bekanntem Zieltempo per Zeitdehnung angeglichen; alle
    folgenden Segmente uebernehmen das Tempo aus ihrem Kontext.
    """
    import torch
    sr = int(model.config.audio_encoder.sampling_rate)
    window = min(30.0, float(settings["max_seconds"])); overlap = float(settings["continue_overlap_seconds"]); fade = float(settings["crossfade_seconds"])
    if not 0 <= fade <= overlap < window: raise ValueError("Audiofortsetzung braucht 0 <= Überblendung <= Kontext < Segmentlänge.")
    bar_s = structure.bar_seconds(bpm or structure.DEFAULT_BPM); bar = int(round(bar_s * sr))
    eps = 1e-6      # 8 / 1.6 ergibt in Gleitkomma sonst 4,99... und damit einen Takt zu wenig
    ctx_bars = max(1, int(overlap / bar_s + eps))
    # EnCodec kodiert ganze Frames (sr/frame_rate Samples): ein Kontext, der kein Vielfaches davon ist, wird gepolstert oder abgeschnitten
    # und die Teilung "Kontext | Neues" im Ergebnis verrutscht. Vorne kuerzen, damit der Kontext weiter auf der Taktgrenze endet.
    hop = max(1, int(round(sr / float(getattr(model.config.audio_encoder, "frame_rate", 50)))))
    ctx_n = ctx_bars * bar; ctx_n -= ctx_n % hop; fade_n = min(int(fade * sr), ctx_n)
    max_new, first_max = int((window - ctx_bars * bar_s) / bar_s + eps), int(window / bar_s + eps)
    if max_new < 1 or first_max < 1: raise ValueError(f"Ein Takt ({bar_s:.1f} s) passt nicht in das Erzeugungsfenster ({window:.0f} s).")
    if seed is not None: torch.manual_seed(seed)
    total_bars = sections[-1].end_bar
    audio = np.zeros(0, dtype=np.float32); committed = 0; first_done = False; tempo_tries = 0
    for sec in sections:
        prompt = make_prompt(sec)
        ctx.log(f"Abschnitt {sec.name}: Takte {sec.start_bar + 1}-{sec.end_bar} · Prompt: {prompt}")
        while committed < sec.end_bar:
            ctx.check(); want = sec.end_bar - committed
            if not first_done:
                nb = min(want, first_max)
                chunk = _chunk(model, processor, prompt, nb * bar_s, settings, device, sr, None)[: nb * bar]
                if len(chunk) < bar: raise RuntimeError("MusicGen hat weniger als einen Takt geliefert.")
                audio = chunk[: (len(chunk) // bar) * bar]; first_done = True
            else:
                nb = min(want, max_new)
                chunk = _chunk(model, processor, prompt, nb * bar_s, settings, device, sr, audio[-ctx_n:])
                got = min((len(chunk) - ctx_n) // bar, nb)
                if got < 1: raise RuntimeError("MusicGen hat keine neue Audiofortsetzung geliefert.")
                audio = crossfade_join(audio, chunk[: ctx_n + got * bar], ctx_n, fade_n)
            if bpm and tempo_tries < 2 and len(audio) >= sr * (12 + 12 * tempo_tries) and bool(config.get("generation", "tempo_correction", True)):
                tempo_tries += 1
                fixed, done = correct_tempo(ctx, config, audio, sr, bpm)
                if done: audio = fixed[: (len(fixed) // bar) * bar]; tempo_tries = 2      # erledigt (korrigiert oder schon im Ziel)
            committed = len(audio) // bar
            ctx.progress(min(committed / total_bars, 0.98), f"Takt {min(committed, total_bars)}/{total_bars} ({sec.name}) · {len(audio) / sr:.0f} s")
    return audio[: total_bars * bar], bar


def fade_edges(audio: np.ndarray, sr: int, seconds: float = 1.5) -> np.ndarray:
    n = min(int(seconds * sr), len(audio) // 4)
    if n > 1:
        audio = audio.copy(); audio[:n] *= np.linspace(0, 1, n, dtype=np.float32); audio[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return audio


def render_piece(ctx: JobContext, db: Database, config: Config, piece_id: int) -> dict:
    piece = db.one("SELECT * FROM pieces WHERE id=?", (piece_id,))
    if not piece: raise KeyError("Stueck nicht gefunden")
    params = json.loads(piece["params"]); require_ai()
    from . import lora
    db.execute("UPDATE pieces SET status='running', updated=? WHERE id=?", (time.time(), piece_id))
    try:
        use_adapters = float(params.get("strength", 1.0)) > 0      # Stärke 0: nur Profile/Beschreibung, beliebig viele Creator
        styles = resolve_styles(db, config, params.get("styles") or {}, limit_mix=use_adapters)
        if not use_adapters: styles["adapters"] = []
        for warning in styles["warnings"]: ctx.log(warning, logging.WARNING)
        user_prompt = str(params.get("prompt", "")); use_profile = bool(params.get("use_profile", True))
        profile_bpm = styles["profile"].get("bpm") if styles["profile"] else None
        target_bpm = float(params["bpm"]) if params.get("bpm") else (bpm_from_text(user_prompt) or (round(float(profile_bpm)) if profile_bpm else None))
        seconds = float(params.get("seconds", 30))
        use_structure = bool(params.get("structure", config.get("generation", "structure", True)))
        sections = structure.plan_sections(seconds, target_bpm) if use_structure else structure.single_section(seconds, target_bpm)
        ctx.log(f"Seed: {params.get('seed')} · Stil-Stärke: {params.get('strength', 1.0)} · Tempo: {target_bpm or 'frei'} BPM · Aufbau: " +
                (" → ".join(f"{sec.name} ({sec.bars})" for sec in sections) if use_structure else "durchgehend"))
        make_prompt = lambda sec: build_prompt(user_prompt, styles["profile"], use_profile, sec.prompt, target_bpm)
        wait_for_comfy(ctx, config)
        device = pick_device(config)
        ctx.log(f"MusicGen lädt auf {device.upper()}.")
        if device == "cpu": ctx.log("Keine GPU: die Erzeugung dauert auf der CPU mit musicgen-large mehrere Minuten pro Sekunde Audio. Eine NVIDIA-GPU (4-Bit) ist deutlich schneller.", logging.WARNING)
        model, processor = load_base(config, device)
        merged_weights = {slug: w for slug, w, _ in styles["adapters"]}
        if styles["adapters"]:
            total = sum(merged_weights.values())      # nur Stile mit Adapter teilen sich die Adapter-Staerke
            adapters = [(lora.load_file(folder), w / total) for _, w, folder in styles["adapters"]]
            apply = lora.attach if getattr(model, "is_quantized_base", False) else lora.merge      # quantisierte Gewichte lassen sich nicht veraendern
            changed = apply(model.decoder, adapters, strength=float(params.get("strength", 1.0)))
            ctx.log("Stil-Mix: " + ", ".join(f"{slug} {w / total:.0%}" for slug, w in merged_weights.items()) + f" ({changed} Schichten angepasst, Staerke {params.get('strength', 1.0)})")
        elif not use_adapters: ctx.log("Stil-Stärke 0: Adapter werden nicht verwendet, der Stil kommt aus den Profilen von " + (", ".join(styles["weights"]) or "keinem Creator") + ".")
        else: ctx.log("Kein trainierter Adapter ausgewaehlt - es wird nur mit dem Basismodell und der Beschreibung erzeugt.", logging.WARNING)
        model.eval(); model.config.use_cache = True
        settings = {k: config.get("generation", k) for k in ("max_seconds", "guidance_scale", "temperature", "top_k", "continue_overlap_seconds", "crossfade_seconds")}
        for key in ("guidance_scale", "temperature"):
            if params.get(key): settings[key] = float(params[key])
        sr = int(model.config.audio_encoder.sampling_rate)
        audio, bar = generate_song(ctx, model, processor, config, sections, make_prompt, settings, device, params.get("seed"), target_bpm)
        raw = audio
        if use_structure: audio = audio * structure.gain_envelope(sections, bar, len(audio), sr)
        audio = fade_edges(structure.master(audio[: int(seconds * sr)], sr), sr)
        try:
            ref = styles["profile"] or {}; model_out, final = measure(raw, sr), measure(audio, sr)
            ctx.log(f"Messung Modell-Ausgabe (vor Pegelverlauf/Mastering): Tempo {model_out['bpm']} BPM (Ziel {target_bpm or '-'}), Dynamikumfang {model_out['dynamic_range_db']} dB, Energieverlauf {model_out['energy_variation']}")
            ctx.log(f"Messung fertiges Stück: Tempo {final['bpm']} BPM, Dynamikumfang {final['dynamic_range_db']} dB, Energieverlauf {final['energy_variation']} (Quell-Songs ~{ref.get('dynamic_range_db', '14-16')} dB, ~0,4-0,55)")
        except Exception as error: ctx.log(f"Messung übersprungen: {error}", logging.WARNING)      # noqa: BLE001
        peak = float(np.abs(audio).max()) or 1.0
        audio = audio * min(1.0, 0.95 / peak)
        folder = config.tracks / str(piece_id); wav = folder / "track.wav"
        media.write_wav(wav, audio, sr)
        try: media.to_mp3(config, wav, folder / "track.mp3")
        except Exception as error: ctx.log(f"MP3-Export uebersprungen: {error}", logging.WARNING)      # noqa: BLE001
        db.execute("UPDATE pieces SET status='done', audio_path=?, error=NULL, updated=? WHERE id=?", (str(wav), time.time(), piece_id))
        ctx.log(f"Fertig: {len(audio) / sr:.0f} s -> {wav}")
        return {"audio": str(wav)}
    except Cancelled:
        db.execute("UPDATE pieces SET status='canceled', updated=? WHERE id=?", (time.time(), piece_id)); raise
    except Exception as error:
        db.execute("UPDATE pieces SET status='error', error=?, updated=? WHERE id=?", (str(error)[:500], time.time(), piece_id))
        raise
