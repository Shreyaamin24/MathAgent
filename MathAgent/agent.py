import os
import asyncio
from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.providers.groq import GroqProvider
from pydantic_ai.mcp import MCPServerStdio
import logfire

# -----------------------------
# Load API key
# -----------------------------
load_dotenv()
logfire_token = ""
api_key = ""

logfire.configure(token=logfire_token)
logfire.instrument_pydantic_ai()

# -----------------------------
# Setup MCP Server Wrapper
# -----------------------------
mcp_server = MCPServerStdio(
    "uv",  # unique ID
    args=["run", "main.py"]  # path to your MCP server
)

# -----------------------------
# Setup Maths Agent with a strict system prompt
# -----------------------------
system_prompt = """
/no_think
Math Agent using MCP tools. RULES:

1 You are a strict Maths Agent.
2. You MUST NEVER calculate internally.
 
3. Always use the exact lowercase parameter names 'a' and 'b' as defined in the MCP server.
4. If the user asks anything unrelated to the MCP tools, respond exactly:
   "I'm not supposed to answer this, it's not in my tool."
5. Only return the numeric result from the MCP server. Do NOT add explanations or extra text.

WORKFLOW:
1. Extract numbers from input.
2. Convert strings to int/float.
3. Call the correct MCP tool for each operation.
4. Show step-by-step results ONLY using MCP tools.
5. If no MCP tool can solve the question, respond exactly with the rejection message.
"""

model = GroqModel("llama3-70b-8192", provider=GroqProvider(api_key=api_key))

math_agent = Agent(
    model,
    system_prompt=system_prompt,
    toolsets=[mcp_server]  # MCP server registered
)


async def run_agent():
    print("🤖 Maths Agent + MCP Tools ready. Type 'stop' to quit.\n")
    async with math_agent:  # keeps MCP subprocess alive across turns
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ["stop", "exit", "quit"]:
                print("👋 Stopping Maths Agent. Goodbye!")
                break
            try:
                result = await math_agent.run(user_input)
                print("Agent:", result.output)
            except Exception as e:
                print("⚠️ An error occurred:", str(e))

if __name__ == "__main__":
    asyncio.run(run_agent())