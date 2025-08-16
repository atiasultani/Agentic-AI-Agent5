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
class MyData(BaseModel):
    name: str
    age: int
    e_mail: str


empolyee = [ MyData(name="ahmed", age=23, e_mail="ahmed@gmail.com"),
             MyData(name="sara", age=25, e_mail="sara@gmail.com"),
             MyData(name="ali", age=30, e_mail="ali@gmail.com")]

#local context functions for the agent performing manager task
#These functions will be called by the agent to fetch employee data.
#They are decorated with @function_tool to indicate they are callable tools for the agent.

@function_tool
async def Empolyees_Data(ctx: RunContextWrapper[MyData]):
    """Fetch the data of employees."""
    return f"detail of empolyees is here : \n{empolyee}\n ."


@function_tool
async def Best_Empolyees_Data(ctx: RunContextWrapper[MyData]):
    """Fetch the data of best employees only in list of empolyee."""
    best_employees = [emp for emp in empolyee if emp.name in ["ali", "sara"]]
    return f"here are detail of best empolyees : ".join([f"{emp.name} ({emp.age} years old, {emp.e_mail})" for emp in best_employees])

#Agent to perform manager task
manager_agent=Agent(
    name="Manager_Agent",
    instructions=(
         """You are a helpful manager assistant. 
            If the user asks for employee details, data, or 2025 hires, 
            you MUST call the `Empolyees_Data` function in agent tool list .and give detail according to user query. 
            and include the returned data in your answer."""),
    model=model,
    tools=[Empolyees_Data, Best_Empolyees_Data],
)

async def main():
    print("Hello from agentic-ai-agent5!")

    prompt=input("How Can I Help You CEO . I am Your Manager ! ")


#Local Context which is run in pc .
#all data not gone to llm only specific data gone which is use less Tokens.
#use streamed in it 

    result=Runner.run_streamed(
        starting_agent=manager_agent,
        input=prompt,
        context=empolyee,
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