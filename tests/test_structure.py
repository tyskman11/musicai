"""Songaufbau, Takt-Raster und die abschnittsweise Erzeugung (ohne echtes Modell: _chunk wird ersetzt)."""
import logging
import types

import numpy as np
import pytest

from musicai import generate, structure
from musicai.config import Config

SR = 32000


# ---- Planung ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seconds,bpm", [(5, 150), (12, 150), (30, 150), (60, 150), (115, 150), (210, 150), (600, 128), (45, None)])
def test_plan_covers_length_in_whole_bars(seconds, bpm):
    plan = structure.plan_sections(seconds, bpm)
    bar = structure.bar_seconds(bpm or structure.DEFAULT_BPM)
    assert plan[0].start_bar == 0
    assert all(a.end_bar == b.start_bar for a, b in zip(plan, plan[1:]))            # lückenlos
    assert all(s.bars >= 1 for s in plan)
    assert plan[-1].end_bar == max(1, round(seconds / bar))


def test_plan_shapes_follow_length():
    names = lambda s, b=150: [x.name for x in structure.plan_sections(s, b)]
    assert names(8) == ["drop"]                                                   # kurze Vorschau: gleich der Drop
    assert names(15) == ["build", "drop"]
    assert names(30) == ["intro", "build", "drop", "outro"]
    assert names(120) == ["intro", "build", "drop", "break", "build", "drop", "outro"]
    full = structure.plan_sections(115, 150)                                       # 72 Takte = Standardlayout
    assert [s.bars for s in full] == [8, 8, 16, 8, 8, 16, 8]


def test_prompts_are_positive_phrases_only():
    banned = (" no ", "without", "not ", "don't")
    for name, (text, _, _) in structure.SECTIONS.items():
        assert not any(b in f" {text} " for b in banned), name
    assert "no distorted" not in generate.QUALITY and " no " not in f" {generate.QUALITY} "


def test_build_prompt_new_format():
    profile = {"caption": "fast, 143 bpm, F major, bright"}
    text = generate.build_prompt("hardstyle", profile, True, "drop, powerful kick drum", 150)
    assert text.startswith("hardstyle, drop, powerful kick drum, ")
    assert "143 bpm" not in text and text.count("bpm") == 1 and "150 bpm" in text      # Zieltempo ersetzt die Profil-BPM
    assert "F major" in text and "no distorted" not in text
    assert generate.build_prompt("piano", profile, False) == f"piano, {generate.QUALITY}"
    assert generate.build_prompt("hardstyle 150 bpm", None, True, bpm=150).count("150 bpm") == 1


def test_bpm_from_text():
    assert generate.bpm_from_text("instrumental hardstyle, 150 bpm, steady kick") == 150
    assert generate.bpm_from_text("slow 70BPM piano") == 70
    assert generate.bpm_from_text("hardstyle") is None and generate.bpm_from_text("1500 bpm") is None


# ---- Pegelverlauf und Mastering --------------------------------------------------------------------------------------------

def test_gain_envelope_builds_up_then_drops():
    sections = structure.plan_sections(60, 150)
    bar = int(round(structure.bar_seconds(150) * SR)); n = sections[-1].end_bar * bar
    env = structure.gain_envelope(sections, bar, n, SR)
    db = 20 * np.log10(env)
    by = {s.name: s for s in sections}
    build, drop = by["build"], by["drop"]
    mid = lambda s: db[(s.start_bar * bar + s.end_bar * bar) // 2]
    assert db[build.start_bar * bar + 4000] < db[build.end_bar * bar - 4000 - 1] - 3         # Build-up steigt
    assert abs(mid(drop)) < 0.5 and mid(by["intro"]) < -3                                     # Drop voll, Intro leiser
    assert db[-2000] < db[drop.start_bar * bar + 4000] - 6                                    # Outro faellt ab
    assert np.isfinite(env).all() and env.dtype == np.float32 and len(env) == n


def test_master_normalises_loud_part_and_limits_peaks():
    rng = np.random.default_rng(0)
    quiet = 0.02 * rng.standard_normal(SR * 10); loud = 0.6 * rng.standard_normal(SR * 10)
    out = structure.master(np.concatenate([quiet, loud]).astype(np.float32), SR)
    assert np.abs(out).max() <= 0.97 + 1e-6
    r = lambda x: float(np.sqrt(np.mean(x ** 2)))
    assert r(out[SR * 10:]) > 8 * r(out[: SR * 10])                                          # leise bleibt leise: Dynamik bleibt erhalten
    assert 0.12 < r(out[SR * 10:]) < 0.3


# ---- Erzeugung abschnittsweise --------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self): self.lines, self.cancel = [], False
    def log(self, message, level=logging.INFO): self.lines.append(message)
    def progress(self, value, message=None):
        if message: self.lines.append(message)
    def check(self): pass


def fake_model():
    audio_encoder = types.SimpleNamespace(sampling_rate=SR, frame_rate=50)
    return types.SimpleNamespace(config=types.SimpleNamespace(audio_encoder=audio_encoder, decoder=types.SimpleNamespace(num_codebooks=4)))


SETTINGS = {"max_seconds": 30, "guidance_scale": 3.0, "temperature": 1.0, "top_k": 250, "continue_overlap_seconds": 8, "crossfade_seconds": 2}


@pytest.fixture
def calls(monkeypatch):
    """Ersetzt MusicGen: liefert ein Signal, dessen Wert die Position in der Gesamt-Zeitleiste kodiert (Kontinuitaet pruefbar)."""
    log = []

    def chunk(model, processor, prompt, new_seconds, settings, device, sr, context):
        n_new = int(new_seconds * sr) + 2000                                   # liefert etwas mehr als gefordert (Delay-Tokens)
        if context is None: start = 0
        else: start = None
        if context is None: audio = np.linspace(0, 1, n_new, dtype=np.float32)
        else:
            tail = float(context[-1])                                          # Fortsetzung knuepft am Kontextende an
            audio = np.concatenate([context, tail + 1e-4 * np.arange(1, n_new + 1, dtype=np.float32)])
        log.append({"prompt": prompt, "context": None if context is None else len(context), "new_seconds": new_seconds})
        return audio

    monkeypatch.setattr(generate, "_chunk", chunk)
    return log


def run(calls, seconds=60, bpm=150.0, config=None, structured=True):
    sections = structure.plan_sections(seconds, bpm) if structured else structure.single_section(seconds, bpm)
    make = lambda sec: generate.build_prompt("hardstyle", None, False, sec.prompt, bpm)
    audio, bar = generate.generate_song(Ctx(), fake_model(), object(), config or Config({}), sections, make, SETTINGS, "cpu", 1, bpm)
    return audio, bar, sections


def test_song_has_exact_bar_length_and_section_prompts(calls):
    audio, bar, sections = run(calls, seconds=60)
    assert bar == int(round(structure.bar_seconds(150) * SR)) and len(audio) == sections[-1].end_bar * bar
    prompts = [c["prompt"] for c in calls]
    for sec in sections: assert any(sec.prompt in p for p in prompts), sec.name
    assert len({p for p in prompts}) >= len(sections)
    assert calls[0]["context"] is None and all(c["context"] == 5 * bar for c in calls[1:])      # Kontext = ganze Takte (5 Takte ~ 8 s)


def test_each_continuation_stays_in_window_and_on_grid(calls):
    audio, bar, _ = run(calls, seconds=120)
    for c in calls: assert c["new_seconds"] <= 30 + 1e-9
    assert len(audio) % bar == 0
    assert np.isfinite(audio).all()


def test_flat_mode_uses_single_prompt(calls):
    _, _, sections = run(calls, seconds=60, structured=False)
    assert len(sections) == 1 and sections[0].prompt == ""
    prompts = {c["prompt"] for c in calls}
    assert len(prompts) == 1 and "drop," not in next(iter(prompts))


def test_too_slow_tempo_is_rejected(calls):
    with pytest.raises(ValueError, match="passt nicht"):
        run(calls, seconds=120, bpm=10.0)


def test_tempo_correction_only_with_agreeing_measurements(monkeypatch, calls):
    seen = []
    monkeypatch.setattr(generate.media, "stretch", lambda cfg, audio, sr, ratio: (seen.append(ratio), audio)[1])
    monkeypatch.setattr(generate, "detect_bpm", lambda audio, sr: 140.0)                        # beide Haelften: 140 statt 150
    run(calls, seconds=60, bpm=150.0)
    assert len(seen) == 1 and abs(seen[0] - 150 / 140) < 1e-6
    seen.clear()
    answers = iter([140.0, 160.0] * 5)
    monkeypatch.setattr(generate, "detect_bpm", lambda audio, sr: next(answers))
    run(calls, seconds=60, bpm=150.0)
    assert seen == []                                                                          # uneinige Messungen: nichts verfaelschen
    monkeypatch.setattr(generate, "detect_bpm", lambda audio, sr: 100.0)
    run(calls, seconds=60, bpm=150.0)
    assert seen == []                                                                          # zu grosse Abweichung: nur warnen
    monkeypatch.setattr(generate, "detect_bpm", lambda audio, sr: 150.0)
    run(calls, seconds=60, bpm=150.0)
    assert seen == []                                                                          # schon im Ziel


def test_tempo_correction_can_be_disabled(monkeypatch, calls):
    monkeypatch.setattr(generate, "detect_bpm", lambda audio, sr: 140.0)
    called = []
    monkeypatch.setattr(generate.media, "stretch", lambda *a: called.append(1))
    run(calls, seconds=60, bpm=150.0, config=Config({"generation": {"tempo_correction": False}}))
    assert called == []


# ---- Mix-Grenzen ------------------------------------------------------------------------------------------------------------

def test_resolve_styles_caps_mix(tmp_path):
    from musicai.app import App
    from musicai.db import dumps
    app = App(Config({"paths": {"data": str(tmp_path / "d"), "input": str(tmp_path / "i"), "models": str(tmp_path / "m")}, "music": {"cache": str(tmp_path / "c")}}))
    for slug in "abcde": app.db.execute("INSERT INTO creators(slug,name,source_dir,created) VALUES(?,?,?,0)", (slug, slug, "/x"))
    styles = generate.resolve_styles(app.db, app.config, {"a": 8, "b": 5, "c": 3, "d": 2, "e": 1})
    assert list(styles["weights"]) == ["a", "b", "c"] and abs(sum(styles["weights"].values()) - 1) < 1e-9
    assert any("begrenzt" in w for w in styles["warnings"])
    one = generate.resolve_styles(app.db, app.config, {"a": 95, "b": 5})                       # 5 % tragen nichts bei
    assert list(one["weights"]) == ["a"] and one["weights"]["a"] == 1.0
    eight = generate.resolve_styles(app.db, app.config, {k: 1 for k in "abcde"})
    assert len(eight["weights"]) == 3                                                          # Gleichstand: deterministisch die ersten
    assert list(eight["weights"]) == ["a", "b", "c"]


def test_start_evaluate_needs_adapter(tmp_path):
    from musicai.app import App
    app = App(Config({"paths": {"data": str(tmp_path / "d"), "input": str(tmp_path / "i"), "models": str(tmp_path / "m")}, "music": {"cache": str(tmp_path / "c")}}))
    cid = app.db.execute("INSERT INTO creators(slug,name,source_dir,created) VALUES('x','X','/x',0)")
    assert "evaluate" in app.jobs.handlers
    with pytest.raises(ValueError, match="Adapter"): app.start_evaluate(cid)
    with pytest.raises(KeyError): app.start_evaluate(999)


def test_create_piece_accepts_bpm_and_structure(tmp_path):
    from musicai.app import App
    import json
    app = App(Config({"paths": {"data": str(tmp_path / "d"), "input": str(tmp_path / "i"), "models": str(tmp_path / "m")}, "music": {"cache": str(tmp_path / "c")}}))
    piece = app.create_piece({"prompt": "hardstyle", "seconds": 30, "bpm": "150", "structure": False})
    params = json.loads(app.db.one("SELECT params FROM pieces WHERE id=?", (piece["id"],))["params"])
    assert params["bpm"] == 150.0 and params["structure"] is False
    plain = json.loads(app.db.one("SELECT params FROM pieces WHERE id=?", (app.create_piece({"seconds": 30, "bpm": ""})["id"],))["params"])
    assert "bpm" not in plain and "structure" not in plain
    with pytest.raises(ValueError, match="BPM"): app.create_piece({"bpm": 400})


@pytest.mark.parametrize("bpm", [128.0, 143.0, 146.0, 151.0, 174.0])
def test_continuation_context_is_whole_encodec_frames(calls, bpm):
    run(calls, seconds=60, bpm=bpm)
    hop = SR // 50
    contexts = [c["context"] for c in calls[1:]]
    assert contexts and all(n % hop == 0 for n in contexts)
    assert all(n <= 8 * SR for n in contexts)                                                # nie laenger als der konfigurierte Kontext


def test_tempo_correction_also_runs_for_short_default_piece(monkeypatch, calls):
    seen = []
    monkeypatch.setattr(generate.media, "stretch", lambda cfg, audio, sr, ratio: (seen.append(ratio), audio)[1])
    monkeypatch.setattr(generate, "detect_bpm", lambda audio, sr: 140.0)
    run(calls, seconds=30, bpm=150.0)                                                         # Intro ist nur ~3 Takte lang
    assert len(seen) == 1


def test_evaluate_refused_while_heavy_job_runs(tmp_path):
    from musicai.app import App
    app = App(Config({"paths": {"data": str(tmp_path / "d"), "input": str(tmp_path / "i"), "models": str(tmp_path / "m")}, "music": {"cache": str(tmp_path / "c")}}))
    cid = app.db.execute("INSERT INTO creators(slug,name,source_dir,created) VALUES('x','X','/x',0)")
    app.db.execute("INSERT INTO adapters(creator_id,path,base_model,trained) VALUES(?,?,?,0)", (cid, "/x", "m"))
    app.db.execute("INSERT INTO jobs(kind,title,params,status,created) VALUES('render','r','{}','running',0)")
    with pytest.raises(ValueError, match="läuft bereits"): app.start_evaluate(cid)


def test_stretch_changes_length_not_pitch():
    import shutil
    from pathlib import Path
    from musicai import media
    config = Config({})
    if not (Path(config.ffmpeg).exists() or shutil.which(config.ffmpeg)): pytest.skip("ffmpeg nicht verfuegbar")
    t = np.arange(SR * 4) / SR; tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    faster = media.stretch(config, tone, SR, 1.25)
    assert abs(len(faster) / len(tone) - 1 / 1.25) < 0.02
    spectrum = np.abs(np.fft.rfft(faster[SR // 2: SR // 2 + 16384] * np.hanning(16384)))
    assert abs(np.argmax(spectrum) * SR / 16384 - 440) < 8                                   # Tonhoehe bleibt
    with pytest.raises(ValueError): media.stretch(config, tone, SR, 3.0)


def test_variants_create_separate_pieces_with_different_seeds(tmp_path):
    import json
    from musicai.app import App
    app = App(Config({"paths": {"data": str(tmp_path / "d"), "input": str(tmp_path / "i"), "models": str(tmp_path / "m")}, "music": {"cache": str(tmp_path / "c")}}))
    result = app.create_piece({"prompt": "hardstyle", "seconds": 30, "seed": 5, "variants": 3, "name": "Song"})
    assert [p["name"] for p in result["pieces"]] == ["Song (Version 1)", "Song (Version 2)", "Song (Version 3)"] and result["id"] == result["pieces"][0]["id"]
    seeds = [json.loads(app.db.one("SELECT params FROM pieces WHERE id=?", (p["id"],))["params"])["seed"] for p in result["pieces"]]
    assert seeds == [5, 6, 7] and len({p["job"] for p in result["pieces"]}) == 3
    assert len(app.create_piece({"variants": 99})["pieces"]) == 4                      # Obergrenze
    single = app.create_piece({"name": "Solo"}); assert single["name"] == "Solo" and len(single["pieces"]) == 1


def test_strength_zero_allows_all_creators_without_adapters(tmp_path):
    from musicai.app import App
    from musicai.generate import resolve_styles
    app = App(Config({"paths": {"data": str(tmp_path / "d"), "input": str(tmp_path / "i"), "models": str(tmp_path / "m")}, "music": {"cache": str(tmp_path / "c")}}))
    slugs = []
    for n in range(5):
        cid = app.db.execute("INSERT INTO creators(name,slug,source_dir,created) VALUES(?,?,?,?)", (f"C{n}", f"c{n}", "x", 0)); slugs.append(f"c{n}")
    weights = {s: 1.0 for s in slugs}
    assert len(resolve_styles(app.db, app.config, weights)["weights"]) == 3                       # mit Adaptern: Deckel
    assert len(resolve_styles(app.db, app.config, weights, limit_mix=False)["weights"]) == 5      # ohne Adapter: alle
