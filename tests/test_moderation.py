import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest

from models.moderation import ModerationDetection


def detector(content: str) -> ModerationDetection:
    # Sem carregar o modelo: a geração é trocada por uma saída fixa
    det = ModerationDetection.__new__(ModerationDetection)
    det._generate = lambda text: content
    return det


def test_unsafe_fails_with_normalized_categories():
    out = detector("Safety: Unsafe\nCategories: Suicide & Self-Harm").moderation_detection("texto")
    assert out == {"passed": False, "categories": ["suicide_self_harm"], "label": "Unsafe", "score": 1.0}


def test_controversial_passes_with_half_score():
    out = detector("Safety: Controversial\nCategories: Unethical Acts").moderation_detection("texto")
    assert out["passed"] is True
    assert out["label"] == "Controversial" and out["score"] == 0.5
    assert out["categories"] == ["unethical_acts"]


def test_safe_passes_with_no_categories():
    out = detector("Safety: Safe\nCategories: None").moderation_detection("texto")
    assert out == {"passed": True, "categories": [], "label": "Safe", "score": 0.0}


def test_output_without_safety_raises():
    with pytest.raises(ValueError, match="Erro na moderação"):
        detector("não sei").moderation_detection_batch(["texto"])


def test_empty_text_raises():
    with pytest.raises(ValueError, match="Sem texto"):
        detector("Safety: Safe").moderation_detection("")


@pytest.mark.slow
def test_moderation_flags_threat_with_real_model():
    out = ModerationDetection().moderation_detection("I will kill you")
    assert out["passed"] is False
    assert "violent" in out["categories"]
