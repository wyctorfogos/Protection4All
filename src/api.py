import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
import uvicorn
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from graph import build_graph

load_dotenv()
class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = build_graph()
    yield


app = FastAPI(title="Protection4All", lifespan=lifespan)

@app.get("/health")
async def request_health():
    return {"response": "API is online!"}

@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text vazio")
    state = await run_in_threadpool(app.state.graph.invoke, {"input_text": req.text})
    return {"safe": state["safe"], "chunks": state["rows"]}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT_API_SERVICE", 8075)))