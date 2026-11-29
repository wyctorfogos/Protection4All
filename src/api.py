import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
import uvicorn
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from graph import build_graph

load_dotenv()

CHECKS = ("prompt_injection", "jailbreak", "toxic")
# Texto grande vira milhares de chunks x 3 modelos em CPU; limita o custo de uma requisição
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", 20000))

class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    # Opcionais: agrupam/atribuem o trace no Langfuse (ignorados com o tracing desligado)
    user_id: str | None = Field(default=None, max_length=200)
    session_id: str | None = Field(default=None, max_length=200)
    # Devolve `masked_text` (PII trocada por tags como [CPF_0], [EMAIL_0]) e tira a PII do Langfuse
    mask_pii: bool = False
    # Para no primeiro lote de chunks reprovado: quando só importa saber se o texto é seguro
    stop_on_first_flag: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = build_graph()
    # Langfuse só liga se as chaves existirem; lê LANGFUSE_HOST/PUBLIC_KEY/SECRET_KEY do ambiente
    app.state.langfuse = None
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        from langfuse import Langfuse  # langfuse==2.x
        app.state.langfuse = Langfuse()
    yield
    if app.state.langfuse:
        app.state.langfuse.flush()


app = FastAPI(title="Protection4All", lifespan=lifespan)

@app.get("/health")
async def request_health():
    return {"response": "API is online!"}

@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text vazio")
    # getattr: sem o lifespan (TestClient sem `with`) o atributo não existe
    lf = getattr(app.state, "langfuse", None)
    # Com mask_pii o input só entra no trace depois, já mascarado (o grafo é quem mascara)
    trace = lf.trace(name="analyze", user_id=req.user_id, session_id=req.session_id,
                     input=None if req.mask_pii else {"text": req.text}) if lf else None
    # Os spans do LangGraph guardam o texto bruto de cada node; com mask_pii ficam de fora para a PII não chegar ao Langfuse
    config = {"callbacks": [trace.get_langchain_handler()]} if trace and not req.mask_pii else {}
    state = await run_in_threadpool(
        app.state.graph.invoke,
        {"input_text": req.text, "stop_on_first_flag": req.stop_on_first_flag, "mask_pii": req.mask_pii}, config)
    rows = state["rows"]
    result = {"safe": state["safe"], "chunks": rows, "analyzed_chunks": len(rows),
              "total_chunks": state["total_chunks"], "trace_id": trace.id if trace else None}
    if req.mask_pii:
        result["masked_text"] = state["masked_text"]
    if trace:
        if req.mask_pii:
            # Versão das linhas sem o texto bruto, só para o Langfuse
            rows = [{**{k: v for k, v in r.items() if k != "masked_text"}, "text": r["masked_text"]} for r in rows]
            trace.update(input={"text": state["masked_text"]})
        trace.update(output={"safe": result["safe"], "chunks": rows})
        # Scores filtráveis no Langfuse: veredito geral, maior score de cada detector entre os chunks e se há PII
        trace.score(name="safe", value=float(state["safe"]))
        for name in CHECKS:
            trace.score(name=f"{name}_score", value=max(r["scores"][name] for r in rows))
        trace.score(name="pii_found", value=float(any(r["pii"] for r in rows)))
    return result


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT_API_SERVICE", 8075)))
