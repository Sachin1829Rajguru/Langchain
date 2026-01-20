from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain.tools import tool
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
from langchain.tools import tool
@tool
def SICalculator(a: float, b:float , c:float) -> float:
    """Calculates Simple Interest"""
    return (a*b*c)/100;
@tool
def CICalculator(a: float, b:float , c:float) -> float:
    """Calculates Compound Interest"""
    amount =a*(1+(b))**c
    return amount-a;
llm_with_tools=model.bind_tools([SICalculator,CICalculator])
result=llm_with_tools.invoke("Who is The captain of Indian national men cricket team in T20?")
print(result)