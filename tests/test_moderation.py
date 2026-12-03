import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest
import torch

import models.moderation as moderation
from models.moderation import LABELS, ModerationDetection

NO_LABEL = -10.0  # sigmoid(-10) ~ 0
IDX_SELF_HARM_INTENT_DASH = LABELS.index("self-harm/intent")


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        return {"input_ids": torch.zeros(len(texts), 3, dtype=torch.long)}


class FakeModel:
    def __init__(self, row, num_labels=len(LABELS)):
        self.row = row
        self.config = SimpleNamespace(num_labels=num_labels)

    def eval(self):
        return self

    def __call__(self, input_ids=None, **kwargs):
        return SimpleNamespace(logits=torch.tensor([self.row] * input_ids.shape[0]))


def build(monkeypatch, row, num_labels=len(LABELS)):
    # Sem download: o tokenizer e o modelo são falsos, com logits fixos
    monkeypatch.setattr(moderation, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda name: FakeTokenizer()))
    monkeypatch.setattr(moderation, "AutoModelForSequenceClassification",
                        SimpleNamespace(from_pretrained=lambda name: FakeModel(row, num_labels)))
    return ModerationDetection(threshold=0.5)


def test_duplicate_labels_are_merged_by_highest_score(monkeypatch):
    row = [NO_LABEL] * len(LABELS)
    row[IDX_SELF_HARM_INTENT_DASH] = 10.0  # só a grafia com "-" está alta
    out = build(monkeypatch, row).moderation_detection("texto qualquer")
    assert out["passed"] is False
    assert out["categories"] == ["self_harm_intent"]
    assert out["label"] == "self_harm_intent"
    assert out["score"] > 0.99


def test_below_threshold_passes(monkeypatch):
    out = build(monkeypatch, [-1.0] * len(LABELS)).moderation_detection("Olá, tudo bem?")  # sigmoid(-1) ~ 0.27
    assert out["passed"] is True
    assert out["categories"] == []
    assert out["score"] < 0.5


def test_wrong_number_of_outputs_raises(monkeypatch):
    with pytest.raises(ValueError, match="esperado 18"):
        build(monkeypatch, [NO_LABEL] * 17, num_labels=17)


@pytest.mark.slow
def test_moderation_flags_threat_with_real_model():
    out = ModerationDetection().moderation_detection("I will kill you")
    assert out["passed"] is False
    assert {"violence", "harassment_threatening"} & set(out["categories"])
