import os
from dotenv import load_dotenv
from typing import cast
import chainlit as cl
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
from agents.run import RunConfig

# Load environment variables
load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Check API key
if not gemini_api_key:
    raise ValueError("❌ GEMINI_API_KEY is not set. Please define it in Railway variables.")

# On chat start
@cl.on_chat_start
async def start():
    external_client = AsyncOpenAI(
        api_key=gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    model = OpenAIChatCompletionsModel(
        model="gemini-2.0-flash",
        openai_client=external_client
    )

    config = RunConfig(
        model=model,
        model_provider=external_client,
        tracing_disabled=True
    )

    # Save history & config in session
    cl.user_session.set("chat_history", [])
    cl.user_session.set("config", config)

    # Create agent
    agent = Agent(
        name="Assistant",
        instructions="I am your helpful AI assistant who can solve all kinds of queries and can also generate emojis",
        model=model
    )
    cl.user_session.set("agent", agent)

    # Send welcome message
    await cl.Message(
        content="👋 Welcome to the AI Assistant! How can I help you today?"
    ).send()


# On message
@cl.on_message
async def main(message: cl.Message):
    msg = cl.Message(content="Thinking...")
    await msg.send()

    agent: Agent = cast(Agent, cl.user_session.get("agent"))
    config: RunConfig = cast(RunConfig, cl.user_session.get("config"))
    history = cl.user_session.get("chat_history") or []
    history.append({"role": "user", "content": message.content})

    try:
        print("\n[CALLING_AGENT_WITH_CONTEXT]\n", history, "\n")
        
        result = Runner.run_streamed(agent, history, run_config=config)
        async for event in result.stream_events():
            if event.type == "raw_response_event" and hasattr(event.data, "delta"):
                await msg.stream_token(event.data.delta)

        history.append({"role": "assistant", "content": msg.content})
        cl.user_session.set("chat_history", history)

        print(f"User : {message.content}")
        print(f"Assistant : {msg.content}")

    except Exception as e:
        await msg.update(content=f"⚠️ Error: {str(e)}")
        print(f"Error: {str(e)}")