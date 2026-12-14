"""Stil-Training: LoRA-Feintuning des MusicGen-Decoders auf den Titeln eines Creators (nur mit bestaetigten Rechten)."""
from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import analysis, media
from .config import Config
from .db import Database
from .jobs import Cancelled, JobContext
from .musicgen import check_load_environment, delay_labels, encode_audio, load_base, pick_device, require_ai
from .profile import canonical_bpm, caption, dominant_bpm

tlog = logging.getLogger("musicai.training")


def adapter_dir(config: Config, slug: str) -> Path:
    return config.models / slug / "adapter"


def collect_clips(ctx: JobContext, db: Database, config: Config, creator_id: int) -> list[tuple[np.ndarray, str]]:
    """Ausschnitte (Audio 32 kHz mono + Caption) gleichmaessig ueber alle analysierten Titel verteilt."""
    sr = int(config.get("music", "sample_rate", 32000)); clip = float(config.get("training", "clip_seconds", 20))
    per_track = int(config.get("training", "clips_per_track", 6)); max_clips = int(config.get("training", "max_clips", 400))
    rows = db.query("SELECT id,title,path,duration,features FROM tracks WHERE creator_id=? AND features IS NOT NULL AND (duration IS NULL OR duration>=?) ORDER BY id", (creator_id, clip + 2))
    if not rows: raise ValueError(f"Keine analysierten Titel mit mindestens {clip + 2:.0f} s - zuerst die Analyse starten.")
    tempo_anchor = dominant_bpm([(json.loads(row["features"])["bpm"], float(row.get("duration") or 1.0)) for row in rows if json.loads(row["features"]).get("bpm", 0) > 0])
    if bool(config.get("training", "dominant_tempo_only", True)) and tempo_anchor:
        original = len(rows)
        rows = [row for row in rows if abs(np.log(max(canonical_bpm(json.loads(row["features"])["bpm"], tempo_anchor), 1e-6) / tempo_anchor)) <= 0.12]
        ctx.log(f"Dominante Tempo-Familie: {tempo_anchor:.0f} BPM – {len(rows)}/{original} Titel fuer einen fokussierten Stil verwendet.")
        if not rows: raise ValueError("Der dominante Tempo-Filter hat keine geeigneten Titel gefunden. training.dominant_tempo_only auf false setzen, um alle Titel zu verwenden.")
    rng = random.Random(7); clips: list[tuple[np.ndarray, str]] = []
    budget = max(1, min(per_track, max_clips // len(rows) or 1))
    for i, row in enumerate(rows, 1):
        ctx.check(); ctx.progress(0.1 * i / len(rows), f"Ausschnitte {i}/{len(rows)}: {row['title']}" if i % 5 == 1 else None)
        duration = float(row["duration"] or 0)
        if duration < clip + 2: continue
        starts = np.linspace(min(5.0, (duration - clip) / 2), max(duration - clip - 5.0, 0.0), budget) if duration > clip + 12 else [0.0]
        for start in starts:
            try:
                audio = media.decode(config, row["path"], sr, start=float(start) + rng.uniform(-1.5, 1.5) * (duration > clip + 12), seconds=clip)
                if len(audio) < sr * clip * 0.95 or float(np.abs(audio).max()) < 1e-3: continue
                features = analysis.analyze(audio, sr)
                features["bpm"] = canonical_bpm(features.get("bpm", 0), tempo_anchor)
                clips.append((audio[: int(sr * clip)], caption(features)))
            except Exception as error:  # noqa: BLE001 - ein defekter Ausschnitt stoppt das Training nicht
                ctx.log(f"  Ausschnitt uebersprungen ({row['title']}): {error}", logging.WARNING)
    rng.shuffle(clips)
    return clips[:max_clips]


def cache_key(db: Database, config: Config, creator_id: int) -> str:
    """Aendert sich, sobald Titel, Analyse oder Ausschnitt-Einstellungen anders sind - dann wird neu gesammelt."""
    import hashlib
    tracks = db.query("SELECT id,size,mtime FROM tracks WHERE creator_id=? AND features IS NOT NULL ORDER BY id", (creator_id,))
    # Die Caption-Version gehoert in den Cache-Key: korrigierte Tempo-Familien
    # duerfen nicht alte, widerspruechliche Trainingsbeschreibungen wiederverwenden.
    parts = [[3, *[config.get("training", k) for k in ("clip_seconds", "clips_per_track", "max_clips", "dominant_tempo_only")]], [(t["id"], t["size"], t["mtime"]) for t in tracks]]
    return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()


def save_cache(path: Path, key: str, codes: list, captions: list[str]) -> None:
    import torch
    torch.save({"key": key, "codes": torch.stack(codes).to(torch.int16), "captions": captions}, path)


def load_cache(path: Path, key: str) -> tuple[list, list[str]] | None:
    if not path.exists(): return None
    import torch
    try: data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - beschaedigter Zwischenspeicher wird einfach neu erzeugt
        return None
    return ([c.long() for c in data["codes"]], list(data["captions"])) if data.get("key") == key else None


def disable_dropout(model: Any) -> int:
    """Schaltet Dropout und Layerdrop des Basismodells ab (die LoRA-Schichten behalten ihr eigenes kleines Dropout).
    MusicGen-large hat dropout=0.1: im Trainingsmodus hob das den Loss des unveraenderten Modells von ~4,2 auf ~8,8 (ueber Zufall 7,62) -
    die Adapter lernten, dieses Rauschen auszugleichen, und verschlechterten dadurch das Modell. -> Anzahl geaenderter Module"""
    import torch
    from . import lora
    own = {id(m) for lm in lora.lora_modules(model).values() for m in lm.modules() if isinstance(m, torch.nn.Dropout)}
    changed = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and id(module) not in own and module.p:
            module.p = 0.0; changed += 1
        for attr in ("dropout", "layerdrop", "activation_dropout", "attention_dropout"):
            if isinstance(getattr(module, attr, None), float) and getattr(module, attr): setattr(module, attr, 0.0); changed += 1
    return changed


def train_loop(ctx: JobContext, model: Any, processor: Any, codes: list[Any], captions: list[str], settings: dict, device: str,
               checkpoint: Any = None, start_epoch: int = 0) -> dict:
    """Trainiert die LoRA-Parameter des (bereits injizierten) Modells. codes: Liste von Tensoren (K, T).
    start_epoch > 0 setzt nach einem Abbruch/Neustart fort: Epochen davor gelten als erledigt (die Gewichte muessen schon geladen sein)."""
    import torch
    from . import lora
    epochs, batch, accum = int(settings["epochs"]), int(settings["batch_size"]), int(settings["grad_accum"])
    params = lora.trainable_parameters(model.decoder)
    optimizer = torch.optim.AdamW(params, lr=float(settings["learning_rate"]), weight_decay=0.01)
    steps_total = max(1, (epochs * len(codes)) // (batch * accum)); step = 0
    use_amp = bool(settings.get("fp16", True)) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad = model.config.decoder.pad_token_id
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(2, steps_total // 10)) * max(0.05, 1 - s / steps_total))
    model.train(); model.text_encoder.eval(); model.audio_encoder.eval()
    ctx.log(f"Dropout des Basismodells abgeschaltet ({disable_dropout(model)} Stellen), nur die LoRA-Schichten behalten ihr eigenes.")
    per_epoch = len(codes) // batch
    start_epoch = max(0, min(int(start_epoch), epochs))
    micro = start_epoch * per_epoch
    step = step0 = micro // accum
    for _ in range(step): scheduler.step()      # Lernraten-Verlauf dort fortsetzen, wo er stand (Adam-Momente starten neu)
    started, losses = time.monotonic(), []
    for epoch in range(start_epoch, epochs):
        order = list(range(len(codes))); random.Random(epoch).shuffle(order)
        for i in range(0, len(order) - batch + 1, batch):
            ctx.check()
            idx = order[i:i + batch]
            labels = delay_labels(torch.stack([codes[j] for j in idx]).to(device), pad)
            text = processor.tokenizer([captions[j] for j in idx], padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=text.input_ids, attention_mask=text.attention_mask, labels=labels).loss
            scaler.scale(loss / accum).backward(); losses.append(float(loss.detach())); micro += 1
            if micro % accum == 0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True); step += 1
                recent = float(np.mean(losses[-accum * 4:]))
                eta = (time.monotonic() - started) / max(1, step - step0) * (steps_total - step)
                eta_minutes = max(0, round(eta / 60))
                eta_text = f"{eta_minutes} min" if eta_minutes < 60 else f"{eta_minutes // 60} h {eta_minutes % 60} min"
                ctx.progress(0.15 + 0.8 * min(step / steps_total, 1.0), f"Epoche {epoch + 1}/{epochs}  Schritt {step}/{steps_total}  Loss {recent:.3f}  ETA {eta_text}")
        if checkpoint: checkpoint(step, float(np.mean(losses[-max(1, len(codes)):])) if losses else 0.0, epoch + 1)
    if losses and losses[0] > 7.0: ctx.log(f"Warnung: der erste Trainings-Loss liegt bei {losses[0]:.2f} (Zufallsniveau 7,62) - der Trainings-Durchlauf ist vermutlich fehlerhaft.", logging.WARNING)
    return {"steps": step, "loss": float(np.mean(losses[-max(1, len(codes)):])) if losses else 0.0, "seconds": time.monotonic() - started}


def resume_epoch(folder: Path, key: str, config: Config, settings: dict, model: Any, clips: int, ctx: JobContext) -> int:
    """Epoche, ab der ein unterbrochenes Training weiterlaeuft (0 = von vorn). Nur wenn Checkpoint, Daten (cache_key),
    Basismodell, Rang und Epochenzahl exakt zum aktuellen Lauf passen; die Gewichte werden dabei in die LoRA-Schichten geladen."""
    from . import lora
    meta_file = folder / "adapter.json"
    if not (folder / "lora.pt").exists() or not meta_file.exists(): return 0
    try: meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError): return 0
    epoch = int(meta.get("epoch") or 0)
    same = (meta.get("partial") is True and 0 < epoch < int(settings["epochs"]) and meta.get("cache_key") == key and meta.get("clips") == clips
            and meta.get("base_model") == config.get("music", "base_model") and meta.get("rank") == settings["lora_rank"] and meta.get("epochs") == settings["epochs"])
    if not same: return 0
    try:
        if not lora.load_into(model.decoder, lora.load_file(folder)): return 0
    except Exception as error:  # noqa: BLE001 - beschaedigter Checkpoint: einfach neu trainieren
        ctx.log(f"Checkpoint nicht lesbar ({error}) - Training beginnt von vorn.", logging.WARNING); return 0
    ctx.log(f"Fortsetzung nach Epoche {epoch}/{settings['epochs']} aus dem gespeicherten Checkpoint (Optimizer-Momente starten neu).")
    return epoch


def diagnose_training_mode(model: Any, processor: Any, codes: list, captions: list, picks: list, pad: int, device: str, batch: int) -> dict:
    """Loss des Basismodells (ohne Adapter) im Trainingsmodus und als Batch. Weicht er vom Auswertungsmodus ab, liegt der Fehler im Trainings-Durchlauf."""
    import torch
    out: dict[str, float] = {}
    ids = picks[:2]
    def run(selection: list) -> float:
        labels = delay_labels(torch.stack([codes[j] for j in selection]).to(device), pad)
        text = processor.tokenizer([captions[j] for j in selection], padding=True, return_tensors="pt").to(device)
        with torch.no_grad(): return float(model(input_ids=text.input_ids, attention_mask=text.attention_mask, labels=labels).loss)
    model.train(); model.text_encoder.eval(); model.audio_encoder.eval()
    try:
        torch.manual_seed(0); out["Trainingsmodus (Dropout an), 2 Clips einzeln"] = float(np.mean([run([j]) for j in ids]))
    finally: model.eval()
    same = [j for j in picks if codes[j].shape == codes[picks[0]].shape][:max(2, batch)]
    if len(same) >= 2: out[f"Auswertungsmodus als Batch aus {len(same)} Clips"] = run(same)
    return out


def evaluate_adapter(ctx: JobContext, db: Database, config: Config, creator_id: int, clips: int = 6, strengths: tuple = (0.1, 0.25, 0.5, 1.0)) -> dict:
    """Misst, ob ein trainierter Adapter wirklich etwas gelernt hat: Loss auf Trainings-Clips mit Basismodell und mit Adapter in
    steigender Staerke (Kurve). Referenz: zufaelliges Raten ueber 2048 Codes ergibt ln(2048) = 7,62.

    Die Kurve trennt die Ursachen: sinkt der Loss bei kleiner Staerke und steigt erst bei grosser, zielt der Adapter richtig, ist aber
    ueberschossen (Lernrate/Schritte zu gross). Steigt er sofort, zeigt das Training in die falsche Richtung. Die kodierten Clips
    stammen aus dem Trainings-Zwischenspeicher (data/work/train_<slug>.pt).
    """
    import math
    creator = db.one("SELECT * FROM creators WHERE id=?", (creator_id,))
    if not creator: raise KeyError("Creator nicht gefunden")
    require_ai()
    import torch
    from . import lora
    folder = adapter_dir(config, creator["slug"]); cache = config.work / f"train_{creator['slug']}.pt"
    if not (folder / "lora.pt").exists(): raise ValueError(f"Für '{creator['name']}' gibt es noch keinen trainierten Adapter.")
    if not cache.exists(): raise ValueError("Der Trainings-Zwischenspeicher fehlt - das Training einmal neu starten (er wird dabei neu angelegt).")
    data = torch.load(cache, map_location="cpu", weights_only=True)
    codes, captions = [c.long() for c in data["codes"]], list(data["captions"])
    picks = sorted({round(i * (len(codes) - 1) / max(1, clips - 1)) for i in range(min(clips, len(codes)))})
    device = pick_device(config); check_load_environment(config, device)
    ctx.log(f"Prüfe Adapter '{creator['name']}' auf {len(picks)} von {len(codes)} Trainings-Clips ({device.upper()}); Basismodell laden ...")
    model, processor = load_base(config, device); model.eval()
    pad = model.config.decoder.pad_token_id
    quantized = bool(getattr(model, "is_quantized_base", False))
    steps = [1.0] if quantized else sorted(set(float(x) for x in strengths))      # eine quantisierte Basis laesst sich nicht stufenweise aufrechnen
    total_runs = 1 + len(steps)

    def mean_loss(label: str, run: int) -> float:
        values = []
        for n, j in enumerate(picks, 1):
            ctx.check()
            labels = delay_labels(codes[j][None].to(device), pad)
            text = processor.tokenizer([captions[j]], padding=True, return_tensors="pt").to(device)
            with torch.no_grad(): values.append(float(model(input_ids=text.input_ids, attention_mask=text.attention_mask, labels=labels).loss))
            ctx.progress(0.05 + 0.9 * (run + n / len(picks)) / total_runs, f"{label}: Clip {n}/{len(picks)}  Loss {values[-1]:.3f}")
        return float(np.mean(values))

    base = mean_loss("Basismodell", 0); curve = {0.0: base}
    if not quantized and not config.get("training", "skip_mode_check", default=False):      # Ursachenpruefung: gleicher Adapter-freier Durchlauf im Trainingsmodus (Dropout) und als Batch
        mode = diagnose_training_mode(model, processor, codes, captions, picks, pad, device, int(config.get("training", "batch_size", default=1) or 1))
        ctx.log("Basismodell, gleiche Clips: " + "; ".join(f"{k}: Loss {v:.3f}" for k, v in mode.items()) + f" (Auswertungsmodus {base:.3f})")
    adapter = lora.load_file(folder); applied = 0.0
    for run, strength in enumerate(steps, 1):
        if quantized: lora.attach(model.decoder, [(adapter, 1.0)], strength=strength)
        else: lora.merge(model.decoder, [(adapter, 1.0)], strength=strength - applied)      # additiv: nur die Differenz zur vorigen Stufe
        applied = strength
        curve[strength] = mean_loss(f"Adapter Stärke {strength:g}", run)
        ctx.log(f"Stärke {strength:g}: Loss {curve[strength]:.3f} (Basismodell {base:.3f})")
    chance = math.log(2048); best = min(curve, key=curve.get); full = curve[max(curve)]
    if base > chance - 0.3: verdict = "Schon das Basismodell liegt nahe am Zufall: das spricht gegen das Training und für ein Problem bei Kodierung, Labels oder Audio-Vorbereitung."
    elif best == 0.0: verdict = "Kein Adapter-Anteil verbessert den Loss, schon kleine Stärken verschlechtern ihn: das Training zielt in die falsche Richtung (Lernrate, Daten und Trainingsablauf prüfen)."
    elif full < base - 0.15: verdict = "Der Adapter hat gelernt (Loss bei voller Stärke deutlich unter dem Basismodell)."
    elif full > base + 0.15: verdict = f"Der Adapter überschießt: am besten ist Stärke {best:g} (Loss {curve[best]:.3f}), bei voller Stärke steigt er auf {full:.3f}. Lernrate senken/weniger Schritte, bis dahin im Studio Stil-Stärke {best:g} verwenden."
    else: verdict = "Der Adapter bringt auf diesen Clips kaum eine Verbesserung."
    ctx.log(f"Ergebnis: Kurve {', '.join(f'{k:g}: {v:.3f}' for k, v in sorted(curve.items()))} (Zufall {chance:.2f}). {verdict}")
    del model
    if device.startswith("cuda"): torch.cuda.empty_cache()
    return {"curve": {str(k): v for k, v in curve.items()}, "best_strength": best, "chance": chance, "clips": len(picks), "verdict": verdict}


def train_creator(ctx: JobContext, db: Database, config: Config, creator_id: int) -> dict:
    creator = db.one("SELECT * FROM creators WHERE id=?", (creator_id,))
    if not creator: raise KeyError("Creator nicht gefunden")
    if not creator["rights"]: raise ValueError(f"Fuer '{creator['name']}' ist die Rechte-Bestaetigung nicht gesetzt - Training gesperrt.")
    require_ai()
    import torch
    from . import lora
    settings = {k: config.get("training", k) for k in ("epochs", "batch_size", "grad_accum", "learning_rate", "lora_rank", "lora_alpha", "lora_dropout", "fp16", "gradient_checkpointing")}
    cache_file = config.work / f"train_{creator['slug']}.pt"; key = cache_key(db, config, creator_id)
    cached = load_cache(cache_file, key)
    device = pick_device(config)
    # Muss vor collect_clips passieren: sonst kostet ein fehlendes GPU-Paket
    # bei grossen Bibliotheken viele Minuten, bevor der Job ohnehin scheitert.
    check_load_environment(config, device)
    if cached:
        codes, captions = cached
        ctx.log(f"Zwischenspeicher gefunden: {len(codes)} fertig kodierte Ausschnitte (Sammeln + Kodieren entfaellt); Basismodell laden ...")
        model, processor = load_base(config, device)
    else:
        ctx.log(f"Stil-Training '{creator['name']}': Ausschnitte sammeln ...")
        clips = collect_clips(ctx, db, config, creator_id)
        if len(clips) < 8: raise ValueError(f"Nur {len(clips)} Ausschnitte - fuer ein Stil-Training werden mindestens 8 (besser einige Dutzend) gebraucht.")
        ctx.log(f"{len(clips)} Ausschnitte a {config.get('training', 'clip_seconds', 20)} s; Basismodell laden ({config.get('music', 'base_model')}) ...")
        model, processor = load_base(config, device)
        codes = []
        for i in range(0, len(clips), 4):
            ctx.check()
            wave = torch.from_numpy(np.stack([c[0] for c in clips[i:i + 4]]))[:, None, :]
            codes.extend(encode_audio(model, wave, device).cpu())
            ctx.progress(0.1 + 0.05 * i / len(clips))
        captions = [c[1] for c in clips]; del clips
        save_cache(cache_file, key, codes, captions); ctx.log("Kodierte Ausschnitte zwischengespeichert (ein erneutes Training startet dann sofort).")
    if device == "cpu": ctx.log("Keine GPU gefunden - Training auf der CPU ist sehr langsam.", logging.WARNING)
    ctx.log("Beispiel-Beschreibungen: " + " | ".join(captions[:3]))
    lora.freeze(model)      # auch Text-/Audio-Encoder: sonst entstehen unnoetige Gradienten (VRAM)
    names = lora.inject(model.decoder, int(settings["lora_rank"]), float(settings["lora_alpha"]), float(settings["lora_dropout"]))
    ctx.log(f"LoRA: {len(names)} Schichten, {sum(p.numel() for p in lora.trainable_parameters(model.decoder)) / 1e6:.1f} M trainierbare Parameter")
    if settings["gradient_checkpointing"]:
        try:
            model.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.decoder.config.use_cache = False
        except Exception as error:  # noqa: BLE001 - optional
            ctx.log(f"Gradient-Checkpointing nicht verfuegbar: {error}", logging.WARNING)
    folder = adapter_dir(config, creator["slug"])
    meta = lambda extra=None: {"creator": creator["slug"], "base_model": config.get("music", "base_model"), "clips": len(codes), "epochs": settings["epochs"], "rank": settings["lora_rank"], **(extra or {})}
    save_checkpoint = lambda step, loss, epoch: lora.save(model.decoder, folder, meta({"steps": step, "loss": loss, "partial": True, "epoch": epoch, "cache_key": key}))
    start_epoch = resume_epoch(folder, key, config, settings, model, len(codes), ctx)
    try:
        result = train_loop(ctx, model, processor, codes, captions, settings, device, checkpoint=save_checkpoint, start_epoch=start_epoch)
    except Cancelled:
        if folder.joinpath("lora.pt").exists(): ctx.log("Abgebrochen - der letzte Epochen-Stand bleibt gespeichert.")
        raise
    lora.save(model.decoder, folder, meta({"steps": result["steps"], "loss": result["loss"], "partial": False, "trained": time.time()}))
    db.execute("INSERT INTO adapters(creator_id,path,base_model,clips,epochs,steps,loss,seconds,trained) VALUES(?,?,?,?,?,?,?,?,?) "
               "ON CONFLICT(creator_id) DO UPDATE SET path=excluded.path, base_model=excluded.base_model, clips=excluded.clips, epochs=excluded.epochs, "
               "steps=excluded.steps, loss=excluded.loss, seconds=excluded.seconds, trained=excluded.trained",
               (creator_id, str(folder), str(config.get("music", "base_model")), len(codes), settings["epochs"], result["steps"], result["loss"], result["seconds"], time.time()))
    ctx.log(f"Fertig: {result['steps']} Schritte, Loss {result['loss']:.3f}, {result['seconds'] / 60:.1f} min -> {folder}")
    del model
    if device.startswith("cuda"): torch.cuda.empty_cache()
    return result
