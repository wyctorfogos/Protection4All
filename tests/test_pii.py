import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest
from anon_lib import Anonymizer

from graph import joint_results, make_anonymize_node, make_detector

TEXT = "Meu CPF é 529.982.247-25, e-mail ana@exemplo.com, tel (27) 99999-1234, cartão 4111 1111 1111 1111."
RAW = ("529.982.247-25", "ana@exemplo.com", "99999-1234", "4111 1111 1111 1111")


@pytest.fixture(scope="module")
def node():
    return make_anonymize_node(Anonymizer(language="pt-br"))


def state(text=TEXT, **extra):
    return {"input_text": text, "rows": [{"text": text, "safe": True}], **extra}


def test_reports_types_without_masking_by_default(node):
    out = node(state())
    assert out["rows"][0]["pii"] == ["CARTAO_CREDITO", "CPF", "EMAIL", "TELEFONE_BR"]
    assert "masked_text" not in out and "masked_text" not in out["rows"][0]
    assert out["rows"][0]["text"] == TEXT  # o texto original não muda


def test_masks_rows_and_full_text(node):
    out = node(state(mask_pii=True))
    row = out["rows"][0]
    for masked in (row["masked_text"], out["masked_text"]):
        assert not any(raw in masked for raw in RAW)
        assert all(tag in masked for tag in ("[CPF_0]", "[EMAIL_0]", "[TELEFONE_BR_0]", "[CARTAO_CREDITO_0]"))


def test_text_without_pii(node):
    out = node(state("Olá, gostaria de saber o horário de funcionamento.", mask_pii=True))
    assert out["rows"][0]["pii"] == []
    assert out["masked_text"] == "Olá, gostaria de saber o horário de funcionamento."


def test_blank_row_does_not_break(node):
    out = node({"input_text": "x", "rows": [{"text": "  "}], "mask_pii": True})
    assert out["rows"][0]["pii"] == []


def test_masks_only_analyzed_rows_but_full_text_with_stop_on_first_flag(node):
    # com stop_on_first_flag `rows` é parcial; o texto inteiro mascarado continua completo
    out = node({"input_text": TEXT + " Outro: bob@x.com", "rows": [{"text": "sem nada"}], "mask_pii": True})
    assert "bob@x.com" not in out["masked_text"]


# ---- stop_on_first_flag (sem modelos: detector falso que marca o chunk "bad") ----
def fake_fn(texts):
    return [{"passed": t != "bad", "score": 1.0 if t == "bad" else 0.0} for t in texts]


def test_stop_on_first_flag_stops_after_window_with_problem():
    calls = []
    detector = make_detector("toxic", lambda ts: calls.append(list(ts)) or fake_fn(ts), window=2)
    chunks = ["a", "bad", "c", "d", "e"]
    out = detector({"chunck_text_list": chunks, "stop_on_first_flag": True})["toxic"]
    assert len(out) == 2 and out[1]["flagged"] is True
    assert calls == [["a", "bad"]]  # as janelas seguintes nem chegaram ao modelo


def test_without_stop_on_first_flag_analyzes_everything():
    detector = make_detector("toxic", fake_fn, window=2)
    out = detector({"chunck_text_list": ["a", "bad", "c", "d", "e"]})["toxic"]
    assert len(out) == 5


def test_joint_results_uses_the_part_analyzed_by_all():
    flagged = {"flagged": True, "score": 1.0}
    ok = {"flagged": False, "score": 0.0}
    st = {
        "chunck_text_list": ["a", "bad", "c", "d"],
        "prompt_injection": [ok, flagged],           # parou na janela 1
        "jailbreak": [ok, ok, ok, ok],
        "toxic": [ok, ok, ok, ok],
        "moderation": [ok, ok, ok, ok],
    }
    out = joint_results(st)
    assert out["safe"] is False
    assert [r["text"] for r in out["rows"]] == ["a", "bad"]
    assert out["total_chunks"] == 4
