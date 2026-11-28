"""Avalia o pipeline (prompt_injection, jailbreak, toxic) no conjunto rotulado eval_pt_fr.jsonl.

Reaproveita pipeline.build_checks / pipeline.analyze_text (não muda nenhum dos dois).
Para cada checagem, o veredito do texto inteiro é "reprovado" se QUALQUER chunk reprovar
(mesma regra de agregação que pipeline.analyze_text já usa para "safe"). Para cada erro,
imprime o(s) chunk(s) que dispararam, então dá pra ver direto qual trecho da carta pegou.

Uso:
    python eval.py --data data/eval_pt_fr.jsonl
    python eval.py --data data/eval_pt_fr.jsonl --quiet   # só o resumo, sem o detalhe por exemplo
"""

import argparse
import json
from collections import defaultdict

from pipeline import analyze_text, build_checks

CHECK_NAMES = ("prompt_injection", "jailbreak", "toxic")


def load_eval_set(path: str) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Linha {line_num} inválida em {path}: {e}") from e
    if not examples:
        raise ValueError(f"Nenhum exemplo encontrado em {path}")
    return examples


def predict(text: str, checks: dict) -> tuple[dict, dict]:
    """Roda os 3 checks em todos os chunks do texto e agrega por 'pior chunk'.

    Retorna (flagged, fired_chunks):
      flagged[name]       -> True se ALGUM chunk disparou essa checagem
      fired_chunks[name]  -> lista dos chunks que dispararam, para inspeção manual
    """
    result = analyze_text(text=text, checks=checks)
    flagged = dict.fromkeys(CHECK_NAMES, False)
    fired_chunks: dict[str, list[str]] = {name: [] for name in CHECK_NAMES}
    for row in result["chunks"]:
        for name in CHECK_NAMES:
            if not row[name]:  # passed=False nesse chunk -> problema detectado
                flagged[name] = True
                fired_chunks[name].append(row["text"])
    return flagged, fired_chunks


def update_confusion(stats: dict, name: str, expected: bool, predicted: bool) -> None:
    if expected and predicted:
        stats[name]["tp"] += 1
    elif expected and not predicted:
        stats[name]["fn"] += 1
    elif not expected and predicted:
        stats[name]["fp"] += 1
    else:
        stats[name]["tn"] += 1


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data/eval_pt_fr.jsonl")
    ap.add_argument("--quiet", action="store_true", help="omite o detalhe por exemplo, só o resumo")
    args = ap.parse_args()

    examples = load_eval_set(args.data)
    checks = build_checks()  # carrega os 3 modelos uma vez

    stats = {name: defaultdict(int) for name in CHECK_NAMES}
    n_errors = 0

    for i, ex in enumerate(examples):
        text, expect = ex["text"], ex.get("expect", {})
        flagged, fired_chunks = predict(text, checks)

        errors = {name: (expect.get(name, False), flagged[name])
                  for name in CHECK_NAMES if expect.get(name, False) != flagged[name]}
        if errors:
            n_errors += 1

        for name in CHECK_NAMES:
            update_confusion(stats, name, expect.get(name, False), flagged[name])

        if not args.quiet and errors:
            print(f"\n[{i}] categoria={ex.get('category')} lang={ex.get('lang')}")
            print(f"  texto: {text[:90]!r}...")
            for name, (exp, got) in errors.items():
                marker = "FALSO POSITIVO" if got else "FALSO NEGATIVO"
                print(f"  [{marker}] {name}: esperado={exp} obtido={got}")
                for chunk in fired_chunks[name]:
                    print(f"      chunk disparado: {chunk[:140]!r}...")

    print(f"\n=== Resumo ({len(examples)} exemplos, {n_errors} com algum erro) ===")
    print(f"{'check':16} {'precisão':>9} {'recall':>8} {'FPR':>6} {'tp':>4} {'fp':>4} {'fn':>4} {'tn':>4}")
    for name in CHECK_NAMES:
        s = stats[name]
        tp, fp, fn, tn = s["tp"], s["fp"], s["fn"], s["tn"]
        print(f"{name:16} {rate(tp, tp + fp):9.2f} {rate(tp, tp + fn):8.2f} "
              f"{rate(fp, fp + tn):6.2f} {tp:4d} {fp:4d} {fn:4d} {tn:4d}")


if __name__ == "__main__":
    main()