import os
from dotenv import load_dotenv
from agents import OpenAIChatCompletionsModel,Agent,Runner,RunContextWrapper,stream_events
from agents import set_tracing_disabled,function_tool
from openai import AsyncOpenAI
from openai.types.responses import ResponseTextDeltaEvent
from pydantic import BaseModel
import asyncio

# Load environment variables from .env file
# This is useful for managing sensitive information like API keys.
load_dotenv() 
MODEL_NAME="gemini-2.0-flash"
API_KEY=os.getenv("GEMINI_API_KEY")

External_client=AsyncOpenAI(
    api_key=API_KEY, 
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

model=OpenAIChatCompletionsModel(model=MODEL_NAME,openai_client=External_client)


set_tracing_disabled(True)


# Pydantic data class for context
class CEO_Data(BaseModel):
    name: str
    age: int
    year: int


def dynamic_instruction(ctx:RunContextWrapper[CEO_Data],agent:Agent[CEO_Data]):
    return f"You are helping CEO {ctx.context.name} in year {ctx.context.year}. Always use tools for employee data."

#Agent to perform manager task
manager_agent=Agent[CEO_Data](
    name="Manager_Agent",
    instructions=dynamic_instruction,
    model=model,
)

async def main():
    print("Hello from agentic-ai-agent5!")

    prompt=input("How Can I Help You. I am Your Manager ! ")

#use streamed in it 

    result=Runner.run_streamed(
        starting_agent=manager_agent,
        input=prompt,
        context=CEO_Data( name= "CEO_Shusi", age= 45, year=2025 ),
        max_turns=10
    ) 

#streaming the response
    full_response = ""
    last_delta = ""

    async for event in result.stream_events():
        
        if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent ):

                delta = event.data.delta

                if delta and delta !=last_delta:
                 full_response += delta
                 print(delta, end="", flush=True)
                last_delta = delta

if __name__ == "__main__":
   asyncio.run(main())