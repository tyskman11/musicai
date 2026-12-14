"""Musik erzeugen: Stil(e) waehlen und mischen -> LoRA-Adapter gewichtet in MusicGen einrechnen -> Segmente erzeugen und verbinden."""
from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from . import media
from .config import Config
from .db import Database
from .jobs import Cancelled, JobContext
from .musicgen import load_base, pick_device, require_ai
from .profile import get_profile, mix_profiles, normalize_weights
from .train import adapter_dir

glog = logging.getLogger("musicai.generation")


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


def resolve_styles(db: Database, config: Config, weights: dict[str, float]) -> dict:
    """Stil-Gewichte (slug -> Gewicht) -> normierte Gewichte, geladene Adapter, gemischtes Profil, Warnungen."""
    if not any(float(v) > 0 for v in weights.values()):
        # Ein Stück ganz ohne Stil (Basismodell-Vergleich) ist gültig; create_piece legt es so an.
        return {"weights": {}, "adapters": [], "profile": None, "warnings": []}
    norm = normalize_weights(weights); adapters, profiles, warnings = [], [], []
    if len(norm) > 2:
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


def build_prompt(user_prompt: str, profile: dict | None, use_profile: bool) -> str:
    """Baut einen belastbaren MusicGen-Prompt.

    Ein leerer Prompt war bisher nur das knappe Profil und lieferte bei
    längeren Stücken häufig unstrukturierte Ergebnisse. Die Qualitätsanker
    bleiben absichtlich allgemein, damit die Nutzerbeschreibung und der
    trainierte Stil weiterhin die kreative Richtung bestimmen.
    """
    requested = user_prompt.strip()
    quality = "coherent arrangement, clean mix, no distorted artifacts"
    if not requested: requested = "original instrumental music, no vocals"
    parts = [requested, quality]
    if profile and use_profile: parts.append(profile["caption"])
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
        styles = resolve_styles(db, config, params.get("styles") or {})
        for warning in styles["warnings"]: ctx.log(warning, logging.WARNING)
        prompt = build_prompt(params.get("prompt", ""), styles["profile"], bool(params.get("use_profile", True)))
        ctx.log(f"Prompt: {prompt}")
        ctx.log(f"Seed: {params.get('seed')} · Stil-Stärke: {params.get('strength', 1.0)}")
        wait_for_comfy(ctx, config)
        device = pick_device(config)
        ctx.log(f"MusicGen lädt auf {device.upper()}.")
        model, processor = load_base(config, device)
        merged_weights = {slug: w for slug, w, _ in styles["adapters"]}
        if styles["adapters"]:
            total = sum(merged_weights.values())      # nur Stile mit Adapter teilen sich die Adapter-Staerke
            adapters = [(lora.load_file(folder), w / total) for _, w, folder in styles["adapters"]]
            apply = lora.attach if getattr(model, "is_quantized_base", False) else lora.merge      # quantisierte Gewichte lassen sich nicht veraendern
            changed = apply(model.decoder, adapters, strength=float(params.get("strength", 1.0)))
            ctx.log("Stil-Mix: " + ", ".join(f"{slug} {w / total:.0%}" for slug, w in merged_weights.items()) + f" ({changed} Schichten angepasst, Staerke {params.get('strength', 1.0)})")
        else: ctx.log("Kein trainierter Adapter ausgewaehlt - es wird nur mit dem Basismodell und der Beschreibung erzeugt.", logging.WARNING)
        model.eval(); model.config.use_cache = True
        settings = {k: config.get("generation", k) for k in ("max_seconds", "guidance_scale", "temperature", "top_k", "continue_overlap_seconds", "crossfade_seconds")}
        for key in ("guidance_scale", "temperature"):
            if params.get(key): settings[key] = float(params[key])
        seconds = float(params.get("seconds", 30)); sr = int(model.config.audio_encoder.sampling_rate)
        audio = fade_edges(generate_audio(ctx, model, processor, prompt, seconds, settings, device, params.get("seed")), sr)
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
