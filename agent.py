import os
import asyncio
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService

# carregar variáveis de ambiente
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
ADK_APP_NAME = os.getenv("ADK_APP_NAME", "nutriXpert")
ADK_MODEL = os.getenv("ADK_MODEL", "gemini-2.0-flash")
ADK_SERIALIZE_RUNNER = os.getenv("ADK_SERIALIZE_RUNNER", "false").lower() in ("1", "true", "yes")
AGENT_OUTPUT_KEY = "answer"


def build_agent() -> LlmAgent:
    """
    Constrói um LlmAgent simples.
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


async def create_runner():
    """
    Cria e retorna um runner + session_service já configurados.
    """
    session_service = DatabaseSessionService(DATABASE_URL)
    agent = build_agent()
    runner = Runner(agent=agent, app_name=ADK_APP_NAME, session_service=session_service)

    runner_lock = asyncio.Lock() if ADK_SERIALIZE_RUNNER else None

    return runner, session_service, runner_lock, ADK_APP_NAME, DATABASE_URL, AGENT_OUTPUT_KEY
