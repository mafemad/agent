# main.py
import os
import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
from utils import append_message_to_state

# ADK imports (ajuste se os nomes mudarem na sua versão)
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai.types import Content, Part

# Config via env
load_dotenv()
ADK_DB_URI = os.getenv("ADK_DB_URI", "sqlite:///./adk_sessions.db")
ADK_APP_NAME = os.getenv("ADK_APP_NAME", "my_simple_adk_app")
ADK_MODEL = os.getenv("ADK_MODEL", "gemini-2.0-flash")
# Se true, somente uma requisição por vez usará o runner (padrão: false)
ADK_SERIALIZE_RUNNER = os.getenv("ADK_SERIALIZE_RUNNER", "false").lower() in ("1", "true", "yes")
AGENT_OUTPUT_KEY = "answer"





app = FastAPI(title="ADK Runner (reutilizável)")

class AgentRequest(BaseModel):
    user_id: str
    session_id: str
    question: str
    # opcionalmente sobrescrever app_name por requisição
    app_name: Optional[str] = None

class SessionMessage(BaseModel):
    id: str
    timestamp: float
    author: str
    role: Optional[str] = None
    text: Optional[str] = None
    # você pode estender com mais campos se quiser

class SessionInfoResponse(BaseModel):
    app_name: str
    user_id: str
    session_id: str
    create_time: Optional[str] = None
    update_time: Optional[str] = None
    state: Optional[dict] = None
    messages: list[SessionMessage] = []
    events: Optional[list] = None  # eventos brutos se disponíveis

def build_simple_agent() -> LlmAgent:
    """
    Constrói um LlmAgent simples. Ajuste instruction/model/tools conforme sua necessidade.
    """
    return LlmAgent(
        name="simple_llm_agent",
        model=ADK_MODEL,
        instruction=(
            "You are a helpful assistant. Answer user questions concisely and politely. "
            "If you are unsure, ask a clarifying question."
        ),
        output_key=AGENT_OUTPUT_KEY,
    )

@app.on_event("startup")
async def startup_event():
    # 1) cria o session service (persistência da memória)
    session_service = DatabaseSessionService(ADK_DB_URI)

    # 2) cria o agente
    agent = build_simple_agent()

    # 3) cria o runner e guarda no app.state para reutilizar
    runner = Runner(agent=agent, app_name=ADK_APP_NAME, session_service=session_service)

    app.state.runner = runner
    app.state.session_service = session_service
    app.state.app_name = ADK_APP_NAME

    # se quisermos serializar acesso ao runner (opcional)
    if ADK_SERIALIZE_RUNNER:
        app.state.runner_lock = asyncio.Lock()
    else:
        app.state.runner_lock = None

    # opcional: log startup
    print("ADK runner criado e pronto. DB_URI:", ADK_DB_URI, "app_name:", ADK_APP_NAME)

@app.on_event("shutdown")
async def shutdown_event():
    # Caso precise fechar/limpar recursos, faça aqui.
    print("Shutdown - limpando recursos ADK (se necessário)")

@app.post("/run-agent")
async def run_agent(req: AgentRequest):
    if not req.user_id or not req.session_id or not req.question:
        raise HTTPException(status_code=400, detail="user_id, session_id and question are required")

    runner: Runner = app.state.runner
    session_service = app.state.session_service
    app_name = req.app_name or app.state.app_name

    # 1) garante sessão existente (state inicializado com messages: [])
    session = await session_service.get_session(app_name=app_name, user_id=req.user_id, session_id=req.session_id)
    if session is None:
        session = await session_service.create_session(app_name=app_name, user_id=req.user_id, session_id=req.session_id, state={"messages": []})

    # 2) salva a mensagem do usuário no state (append)
    await append_message_to_state(session_service, app_name, req.user_id, req.session_id,
                                  author="user", role="user", text=req.question)

    # 3) prepara conteúdo para o runner
    content = Content(role="user", parts=[Part(text=req.question)])

    # 4) executa o runner e coleta resposta final
    final_text = ""
    try:
        async for event in runner.run_async(user_id=req.user_id, session_id=req.session_id, new_message=content):
            if getattr(event, "content", None) and getattr(event.content, "parts", None):
                for p in event.content.parts:
                    if getattr(p, "text", None):
                        final_text += p.text
            try:
                if event.is_final_response():
                    break
            except Exception:
                pass
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ADK runner error: {e}")

    if not final_text:
        raise HTTPException(status_code=502, detail="Agent did not produce a final response")

    # 5) salva a resposta do agente no state (append)
    await append_message_to_state(session_service, app_name, req.user_id, req.session_id,
                                  author="assistant", role="assistant", text=final_text)

    # 6) retorna resposta e o histórico completo (lê sessão atualizada)
    updated_session = await session_service.get_session(app_name=app_name, user_id=req.user_id, session_id=req.session_id)
    messages = []
    if updated_session and getattr(updated_session, "state", None):
        messages = updated_session.state.get("messages", [])

    return {
        "user_id": req.user_id,
        "session_id": req.session_id,
        "answer": final_text.strip(),
        "history": messages
    }



@app.get("/sessions/{user_id}/{session_id}", response_model=SessionInfoResponse)
async def get_session_history(user_id: str, session_id: str, app_name: Optional[str] = None):
    session_service = app.state.session_service
    app_name = app_name or app.state.app_name

    session = await session_service.get_session(app_name=app_name, user_id=user_id, session_id=session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    state = getattr(session, "state", None) or {}
    raw_messages = state.get("messages", [])

    # Dedupe por id, preservando ordem
    seen = set()
    deduped = []
    for m in raw_messages:
        mid = m.get("id")
        if mid in seen:
            continue
        seen.add(mid)
        deduped.append(m)

    # Se existir output_key com mesmo texto que a última mensagem do assistant, removemos para evitar dupla exibição
    last_assistant_text = None
    if deduped and deduped[-1].get("author") == "assistant":
        last_assistant_text = (deduped[-1].get("text") or "").strip()

    # copia do state pra não alterar o DB; vamos remover 'messages' da cópia e também chaves redundantes
    state_for_response = dict(state)
    state_for_response.pop("messages", None)
    for key in (AGENT_OUTPUT_KEY, "answer", "last_answer"):
        if key in state_for_response:
            val = state_for_response.get(key)
            if val is None:
                state_for_response.pop(key, None)
            else:
                # se val é igual ao last_assistant_text, remova — evita duplicação visível
                try:
                    if last_assistant_text and str(val).strip() == last_assistant_text:
                        state_for_response.pop(key, None)
                except Exception:
                    # em caso de qualquer problema, mantenha a chave (não falhar)
                    pass

    # normaliza mensagens para o formato de response
    messages_out = []
    for m in deduped:
        messages_out.append(SessionMessage(
            id=m.get("id", ""),
            timestamp=m.get("timestamp", 0),
            author=m.get("author", ""),
            role=m.get("role"),
            text=m.get("text")
        ))

    # events: tentamos recuperar, se a API do session_service expuser
    events_output = None
    for candidate in ("get_events", "list_events", "list_session_events", "get_session_events"):
        fn = getattr(session_service, candidate, None)
        if callable(fn):
            try:
                try:
                    events = await fn(session)
                except TypeError:
                    events = await fn(app_name=app_name, user_id=user_id, session_id=session_id)
                events_output = []
                for e in events:
                    text = None
                    content = getattr(e, "content", None)
                    if content and getattr(content, "parts", None):
                        parts = []
                        for p in content.parts:
                            parts.append(getattr(p, "text", None) or "")
                        text = "".join(parts).strip() or None

                    actions = getattr(e, "actions", None)
                    state_delta = None
                    if actions and getattr(actions, "state_delta", None) is not None:
                        state_delta = actions.state_delta

                    events_output.append({
                        "invocation_id": getattr(e, "invocation_id", None) or getattr(e, "id", None),
                        "author": getattr(e, "author", None),
                        "timestamp": getattr(e, "timestamp", None),
                        "text": text,
                        "state_delta": state_delta,
                    })
                break
            except Exception:
                events_output = None
                continue

    return SessionInfoResponse(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        create_time=getattr(session, "create_time", None),
        update_time=getattr(session, "update_time", None),
        state=state_for_response,
        messages=messages_out,
        events=events_output
    )