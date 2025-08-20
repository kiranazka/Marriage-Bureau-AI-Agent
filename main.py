
from agents import Agent, Runner, OpenAIChatCompletionsModel, set_tracing_disabled, function_tool
from dotenv import load_dotenv
import os
from openai import AsyncOpenAI
import asyncio
import chainlit as cl


# Load environment variables
load_dotenv()
set_tracing_disabled(True)

# API Key
API_KEY = os.getenv("GEMINI_API_KEY")

# External client for Gemini
external_client = AsyncOpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai",
)

# Model
model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client,
)

# Tool: Get user data based on min age
@function_tool
def get_user_data(min_age: int) -> list[dict]:
    """Get matches with minimum age filter."""
    all_users = [
        {"name": "Azka", "age": 25},
        {"name": "Kinza", "age": 28},
        {"name": "Iqra", "age": 35},
    ]
    return [user for user in all_users if user["age"] >= min_age]

# Tool: Send WhatsApp message
@function_tool
def send_whatsapp_message(number: str, message: str) -> str:
    """Send a WhatsApp message (simulation)."""
    return f"WhatsApp message sent to {number}: {message}"

# Marriage Bureau Agent
MarriageBureauAgent = Agent(
    name="Marriage Bureau Agent",
    instructions=(
        "You are a rishty wali aunty. Find the matches from a custom tool based on age only. "
        "Reply short & send WhatsApp message only if the user asks."
    ),
    model=model,
    tools=[get_user_data, send_whatsapp_message],
)

# On chat start
@cl.on_chat_start
async def start():
    cl.user_session.set("history", [])
    await cl.send_message("💍 Welcome to Marriage Bureau Agent! How can I assist you today?")

# On message
@cl.on_message
async def main(message: cl.Message):
    await cl.Message(content="Thinking...").send()

    history = cl.user_session.get("history") or []
    history.append({"role": "user", "content": message.content})

    result = Runner.run_sync(
        starting_agent=MarriageBureauAgent,
        input=history,
    )

    history.append({"role": "assistant", "content": result.final_output})
    cl.user_session.set("history", history)

    await cl.Message(content=result.final_output).send()
