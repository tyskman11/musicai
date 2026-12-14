"""Training fortsetzen: Checkpoint laden und die Bedingungen, unter denen das erlaubt ist (nur torch noetig)."""
import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from musicai import lora
from musicai.config import Config
from musicai.train import resume_epoch


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.fc1 = nn.Linear(6, 6), nn.Linear(6, 8)


class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.decoder = Decoder()


class Ctx:
    def __init__(self): self.lines = []
    def log(self, message, level=0): self.lines.append(message)


SETTINGS = {"epochs": 3, "lora_rank": 4}
CONFIG = Config({"music": {"base_model": "facebook/musicgen-small"}})


def trained(tmp_path, **meta):
    """Gibt (Modell mit nicht-trivialen LoRA-Gewichten, Ordner) zurueck und schreibt einen Checkpoint."""
    model = Model(); lora.inject(model.decoder, rank=4, alpha=8, dropout=0.0)
    for m in lora.lora_modules(model.decoder).values(): nn.init.normal_(m.B, std=0.1)
    base = {"partial": True, "epoch": 1, "cache_key": "k", "clips": 10, "base_model": "facebook/musicgen-small", "rank": 4, "epochs": 3}
    folder = tmp_path / "adapter"; lora.save(model.decoder, folder, {**base, **meta})
    return model, folder


def fresh():
    model = Model(); lora.inject(model.decoder, rank=4, alpha=8, dropout=0.0); return model


def test_load_into_restores_weights(tmp_path):
    model, folder = trained(tmp_path)
    target = fresh()
    assert lora.load_into(target.decoder, lora.load_file(folder))
    for name, m in lora.lora_modules(model.decoder).items():
        other = lora.lora_modules(target.decoder)[name]
        assert torch.allclose(m.B.half().float(), other.B, atol=1e-6) and torch.allclose(m.A.half().float(), other.A, atol=1e-6)


def test_load_into_rejects_other_rank(tmp_path):
    _, folder = trained(tmp_path)
    other = Model(); lora.inject(other.decoder, rank=2, alpha=8, dropout=0.0)
    before = [p.clone() for p in lora.trainable_parameters(other.decoder)]
    assert not lora.load_into(other.decoder, lora.load_file(folder))
    assert all(torch.equal(a, b) for a, b in zip(before, lora.trainable_parameters(other.decoder)))      # unveraendert


def test_resume_continues_matching_checkpoint(tmp_path):
    _, folder = trained(tmp_path)
    ctx, target = Ctx(), fresh()
    assert resume_epoch(folder, "k", CONFIG, SETTINGS, target, 10, ctx) == 1
    assert any("Fortsetzung" in line for line in ctx.lines)
    assert any(float(m.B.abs().max()) > 0 for m in lora.lora_modules(target.decoder).values())


@pytest.mark.parametrize("change", [
    {"partial": False}, {"epoch": 0}, {"epoch": 3}, {"cache_key": "other"}, {"clips": 11},
    {"base_model": "facebook/musicgen-large"}, {"rank": 8}, {"epochs": 5}])
def test_resume_refused_when_anything_differs(tmp_path, change):
    _, folder = trained(tmp_path, **change)
    target = fresh(); before = [p.clone() for p in lora.trainable_parameters(target.decoder)]
    assert resume_epoch(folder, "k", CONFIG, SETTINGS, target, 10, Ctx()) == 0
    assert all(torch.equal(a, b) for a, b in zip(before, lora.trainable_parameters(target.decoder)))


def test_resume_without_or_with_broken_checkpoint(tmp_path):
    assert resume_epoch(tmp_path / "none", "k", CONFIG, SETTINGS, fresh(), 10, Ctx()) == 0
    _, folder = trained(tmp_path)
    (folder / "lora.pt").write_bytes(b"kaputt"); ctx = Ctx()
    assert resume_epoch(folder, "k", CONFIG, SETTINGS, fresh(), 10, ctx) == 0 and any("nicht lesbar" in l for l in ctx.lines)
    (folder / "adapter.json").write_text("{kaputt", encoding="utf-8")
    assert resume_epoch(folder, "k", CONFIG, SETTINGS, fresh(), 10, Ctx()) == 0


def test_disable_dropout_keeps_lora_dropout():
    torch = pytest.importorskip("torch")
    from musicai import lora
    from musicai.train import disable_dropout
    class Layer(torch.nn.Module):
        def __init__(self): super().__init__(); self.dropout = 0.1; self.q_proj = torch.nn.Linear(4, 4); self.drop = torch.nn.Dropout(0.1)
    root = torch.nn.Module(); root.layer = Layer(); lora.inject(root, 2, 4, 0.05)
    assert disable_dropout(root) >= 2
    assert root.layer.dropout == 0.0 and root.layer.drop.p == 0.0 and root.layer.q_proj.dropout.p == 0.05
