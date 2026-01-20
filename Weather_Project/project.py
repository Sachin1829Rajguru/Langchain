from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
from langchain_core.tools import tool
import requests
from langchain_community.tools import DuckDuckGoSearchRun
search_tool = DuckDuckGoSearchRun()
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city using WeatherAPI."""
    url = f"http://api.weatherapi.com/v1/current.json?key=beffdbc531adf2d4ce8f4cbf1ba7e925&q={city}"
    response= requests.get(url)
    return response.json()
from langchain.agents import create_react_agent,AgentExecutor
from langchain import hub
prompt=hub.pull("hwchase17/react")
agent = create_react_agent(
    llm=model,
    tools=[get_weather,search_tool],
    prompt=prompt
)
agent_executor = AgentExecutor(
    agent=agent,
    tools=[get_weather,search_tool],
    verbose=True
)
response = agent_executor.invoke({"input": "Find the capital of Madhya Pradesh, then find it's current weather condition"})
print(response)