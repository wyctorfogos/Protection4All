"""Avalia o pipeline (prompt_injection, jailbreak, toxic) no conjunto rotulado eval_pt_fr.jsonl.

Roda o MESMO grafo que a API serve (graph.build_graph). Para cada checagem, o veredito do
texto inteiro é "reprovado" se QUALQUER chunk reprovar. Para cada erro, imprime o(s) chunk(s)
que dispararam. No fim, uma varredura de limiar usa o score máximo do documento.

Uso:
    python eval.py --data data/eval_pt_fr.jsonl
    python eval.py --data data/eval_pt_fr.jsonl --quiet   # só o resumo, sem o detalhe por exemplo
    python eval.py --min-recall 0.8 --max-fpr 0.2         # sai com código 1 se alguma checagem piorar (CI)
"""

import argparse
import json
import sys
from collections import defaultdict

from graph import build_graph

CHECK_NAMES = ("prompt_injection", "jailbreak", "toxic")
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)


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


def predict(text: str, graph) -> tuple[dict, dict, dict]:
    """Roda o MESMO grafo que a API serve e agrega por 'pior chunk'.

    Retorna (flagged, fired_chunks, max_scores):
      flagged[name]       -> True se ALGUM chunk disparou essa checagem
      fired_chunks[name]  -> lista dos chunks que dispararam, para inspeção manual
      max_scores[name]    -> maior score entre os chunks (base para calibrar o limiar)
    """
    state = graph.invoke({"input_text": text})
    flagged = dict.fromkeys(CHECK_NAMES, False)
    fired_chunks: dict[str, list[str]] = {name: [] for name in CHECK_NAMES}
    max_scores = dict.fromkeys(CHECK_NAMES, 0.0)
    for row in state["rows"]:
        for name in CHECK_NAMES:
            max_scores[name] = max(max_scores[name], row["scores"][name])
            if row[name]:  # no grafo, True = problema detectado (o contrário do antigo "passed")
                flagged[name] = True
                fired_chunks[name].append(row["text"])
    return flagged, fired_chunks, max_scores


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


def sweep(scored: dict) -> None:
    """Recall e FPR por limiar, usando o score máximo do documento (sem rodar os modelos de novo)."""
    print("\n=== Varredura de limiar (score máximo do documento) ===")
    for name in CHECK_NAMES:
        pos = [sc for exp, sc in scored[name] if exp]
        neg = [sc for exp, sc in scored[name] if not exp]
        print(name)
        for t in THRESHOLDS:
            print(f"  limiar {t:4.2f}  recall {rate(sum(sc >= t for sc in pos), len(pos)):5.2f}"
                  f"  FPR {rate(sum(sc >= t for sc in neg), len(neg)):5.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data/eval_pt_fr.jsonl")
    ap.add_argument("--quiet", action="store_true", help="omite o detalhe por exemplo, só o resumo")
    ap.add_argument("--min-recall", type=float, help="falha (exit 1) se o recall de alguma checagem ficar abaixo")
    ap.add_argument("--max-fpr", type=float, help="falha (exit 1) se o FPR de alguma checagem ficar acima")
    args = ap.parse_args()

    examples = load_eval_set(args.data)
    graph = build_graph()  # carrega os 3 modelos uma vez

    stats = {name: defaultdict(int) for name in CHECK_NAMES}
    scored = {name: [] for name in CHECK_NAMES}
    n_errors = 0

    for i, ex in enumerate(examples):
        text, expect = ex["text"], ex.get("expect", {})
        flagged, fired_chunks, max_scores = predict(text, graph)

        errors = {name: (expect.get(name, False), flagged[name])
                  for name in CHECK_NAMES if expect.get(name, False) != flagged[name]}
        if errors:
            n_errors += 1

        for name in CHECK_NAMES:
            update_confusion(stats, name, expect.get(name, False), flagged[name])
            scored[name].append((expect.get(name, False), max_scores[name]))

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
    failures = []
    for name in CHECK_NAMES:
        s = stats[name]
        tp, fp, fn, tn = s["tp"], s["fp"], s["fn"], s["tn"]
        recall, fpr = rate(tp, tp + fn), rate(fp, fp + tn)
        print(f"{name:16} {rate(tp, tp + fp):9.2f} {recall:8.2f} {fpr:6.2f} {tp:4d} {fp:4d} {fn:4d} {tn:4d}")
        # nan (checagem sem exemplos positivos/negativos) não reprova: as comparações com nan dão False
        if args.min_recall is not None and recall < args.min_recall:
            failures.append(f"{name}: recall {recall:.2f} < {args.min_recall}")
        if args.max_fpr is not None and fpr > args.max_fpr:
            failures.append(f"{name}: FPR {fpr:.2f} > {args.max_fpr}")

    sweep(scored)
    if failures:
        print("\nREPROVADO:\n  " + "\n  ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()