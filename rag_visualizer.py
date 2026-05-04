# rag_visualizer.py

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, HTMLResponse
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import Tool
from langchain.agents import create_agent
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

import asyncio
import json
import time
from contextlib import asynccontextmanager

# ---------------------------
# 1. WebSocket broadcast
# ---------------------------
clients: list[WebSocket] = []
_main_loop: asyncio.AbstractEventLoop | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    yield

app = FastAPI(lifespan=lifespan)

async def _broadcast(data: dict):
    msg = json.dumps(data)
    dead = []
    for ws in clients:
        try:
            await ws.send_text(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.remove(ws)

def emit(step: str, label: str, icon: str, detail: str = ""):
    """Thread-safe emit from sync LangChain callbacks."""
    if _main_loop is None:
        return
    payload = {"step": step, "label": label, "icon": icon,
               "detail": detail, "ts": round(time.time() * 1000)}
    try:
        asyncio.run_coroutine_threadsafe(_broadcast(payload), _main_loop)
    except Exception as e:
        print(f"[emit error] {e}")

# ---------------------------
# 2. Rich Callback Handler
# ---------------------------
class VisualizerCallback(BaseCallbackHandler):

    def on_chain_start(self, serialized, inputs, **kwargs):
        if isinstance(inputs, dict):
            inp = list(inputs.values())[0] if inputs else ""
        elif isinstance(inputs, list):
            inp = inputs[0] if inputs else ""
        else:
            inp = inputs
        emit("chain_start", "Chain Started", "🔗",
             f"Input: {str(inp)[:140]}")

    def on_chain_end(self, outputs, **kwargs):
        if isinstance(outputs, dict):
            out = list(outputs.values())[0] if outputs else ""
        elif isinstance(outputs, list):
            out = outputs[-1] if outputs else ""
        else:
            out = outputs
        emit("chain_end", "Chain Complete", "✅",
             f"Output: {str(out)[:140]}")

    def on_llm_start(self, serialized, prompts, **kwargs):
        total_chars = sum(len(p) for p in prompts)
        emit("llm_start", "LLM Thinking", "🧠",
             f"Model: {serialized.get('name', 'GPT-4')} · ~{total_chars // 4} prompt tokens")

    def on_llm_end(self, response, **kwargs):
        text = ""
        if response.generations:
            text = response.generations[0][0].text
        usage = getattr(response, "llm_output", {}) or {}
        token_info = ""
        if usage.get("token_usage"):
            tu = usage["token_usage"]
            token_info = f" · {tu.get('total_tokens', '?')} tokens used"
        emit("llm_end", "LLM Response Ready", "💡",
             f"{text[:180]}{token_info}")

    def on_tool_start(self, serialized, input_str, **kwargs):
        emit("tool_start", f"Tool: {serialized.get('name', 'KnowledgeBase')}", "🛠",
             f"Query: {str(input_str)[:140]}")

    def on_tool_end(self, output, **kwargs):
        lines = str(output).strip().split("\n")
        preview = " | ".join(l.strip() for l in lines[:3] if l.strip())
        emit("tool_end", "Tool Result", "📦", preview[:200])

    def on_retriever_start(self, serialized, query, **kwargs):
        emit("retriever_start", "Retrieving Docs", "🔍",
             f"Query: {str(query)[:140]}")

    def on_retriever_end(self, documents, **kwargs):
        count = len(documents)
        snippets = " · ".join(d.page_content[:50] for d in documents[:3])
        emit("retriever_end", f"Got {count} Doc{'s' if count != 1 else ''}", "📄",
             snippets[:200])

    def on_agent_action(self, action, **kwargs):
        emit("agent_action", f"Agent → {action.tool}", "🤖",
             f"Input: {str(action.tool_input)[:140]}")

    def on_agent_finish(self, finish, **kwargs):
        output = finish.return_values.get("output", "")
        emit("agent_finish", "Agent Finished", "🏁", str(output)[:200])

# ---------------------------
# 3. LangChain setup
# ---------------------------
cb = VisualizerCallback()

llm = ChatOpenAI(
    temperature=0,
    model="gpt-4",
    callbacks=[cb],
    streaming=False
)

checkpointer = MemorySaver()

docs = [
    "CI/CD automates deployment pipelines and enables fast, reliable software releases.",
    "Terraform is used for infrastructure as code, allowing declarative cloud provisioning.",
    "Kubernetes manages containers at scale with auto-scaling, rolling updates, and health checks.",
    "Logs help debug production systems; structured logging makes them queryable.",
    "Prometheus and Grafana are commonly used for metrics collection and dashboards.",
    "Docker containers package applications with their dependencies for consistent environments.",
    "Service meshes like Istio handle mTLS, observability, and traffic management between microservices.",
    "GitOps uses Git as the single source of truth for infrastructure and application config.",
]

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_texts(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

def retrieve_docs(query: str) -> str:
    results = retriever.invoke(query)
    return "\n".join(f"[{i+1}] {doc.page_content}" for i, doc in enumerate(results))

retrieval_tool = Tool(
    name="DevOpsKnowledgeBase",
    func=retrieve_docs,
    description="Retrieves relevant DevOps documentation and best practices. Use this for any technical question."
)

agent = create_agent(
    model=llm,
    tools=[retrieval_tool],
    checkpointer=checkpointer
)

# ---------------------------
# 4. Routes
# ---------------------------
@app.get("/")
async def root():
    return FileResponse("index.html")

@app.get("/ask")
async def ask(query: str):
    emit("query_received", "Query Received", "⚡", query)
    await asyncio.sleep(0.05)
    try:
        response = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: agent.invoke(
                {"messages": [HumanMessage(content=query)]},
                config={"configurable": {"thread_id": "default"}, "callbacks": [cb]}
            )
        )
        result = response["messages"][-1].content
        await _broadcast({"step": "final_answer", "label": "Final Answer",
                          "icon": "🎯", "detail": result, "ts": round(time.time() * 1000)})
        return {"response": result}
    except Exception as e:
        await _broadcast({"step": "error", "label": "Error", "icon": "❌",
                          "detail": str(e), "ts": round(time.time() * 1000)})
        return {"error": str(e)}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except Exception:
        if websocket in clients:
            clients.remove(websocket)
