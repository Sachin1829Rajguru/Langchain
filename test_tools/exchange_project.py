from langchain_core.tools import InjectedToolArg,tool
from typing import Annotated
import requests
import json
@tool
def get_conversion_factor(base_curr: str, target_curr: str) -> float:
    """Get the conversion factor between two currencies.
    Args:
        base_curr (str): The base currency code.
        target_curr (str): The target currency code.
    Returns:
        float: The conversion factor between the two currencies.
    """
    url=f"https://api.exconvert.com/convert?from={base_curr}&to={target_curr}&amount=1&access_key=fa248b07-ddfdb521-f3f678ca-714d5cde"
    response= requests.get(url)
    return (response.json())['result']['rate']

@tool
def convert_currency(base_curr_value: float, conversion_rate:Annotated[float,InjectedToolArg]) -> float:
    """Convert an amount from one currency to another.
    Args:
        base_curr_value (float): The amount to convert.
        conversion_rate (float): The conversion rate between the two currencies.
    Returns:
        float: The converted amount in the target currency.
    """
    return base_curr_value * conversion_rate


from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
load_dotenv()
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
llm_with_tools=llm.bind_tools([get_conversion_factor,convert_currency])
prompt = PromptTemplate.from_template(
        "Convert {amount} {from_currency} to {to_currency} and give the final amount. Use the tools in sequential manner."
)
amount=float(input("Enter amount to convert: "))
from_currency=input("Enter base currency code (e.g., USD): ")
to_currency=input("Enter target currency code (e.g., EUR): ")
query = prompt.format(
    amount=amount,
    from_currency=from_currency,
    to_currency=to_currency
)
messages=[HumanMessage(content=query)]
llm_message=llm_with_tools.invoke(messages)
messages.append(llm_message)


for tool_call in llm_message.tool_calls:
  if tool_call['name'] == 'get_conversion_factor':
    tool_message1 = get_conversion_factor.invoke(tool_call)
    conversion_rate = float(tool_message1.content)
    messages.append(tool_message1)

  if tool_call['name'] == 'convert_currency':
    tool_call['args']['conversion_rate'] = conversion_rate
    tool_message2 = convert_currency.invoke(tool_call)
    messages.append(tool_message2)
result=llm_with_tools.invoke(messages).content
print("Final converted amount:", result)