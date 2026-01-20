from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
class Review(TypedDict):
    summary: str
    sentiment: str
structured_response = model.with_structured_output(Review)
result = structured_response.invoke(
    "The hardware is great, but the software feels bloated. "
    "There are too many pre-installed apps that I can't remove. "
    "Also, the UI looks outdated compared to other brands. "
    "Hoping for a software update to fix this."
)
print(result["summary"])
print(result["sentiment"])
