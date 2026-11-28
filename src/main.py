import json

from graph import build_graph
from utils import read_data

if __name__=="__main__":
    input_text = read_data("./data/teste.jsonl")
    graph = build_graph()  # carrega os modelos uma vez, fora do loop

    for index, item in enumerate(input_text):
        print(f"\n\nIndex:{index}\n")
        state = graph.invoke({"input_text": item["teste"]})
        result = {"safe": state["safe"], "chunks": state["rows"]}
        print(json.dumps(result, ensure_ascii=False, indent=2))