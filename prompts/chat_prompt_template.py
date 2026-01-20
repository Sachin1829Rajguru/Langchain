from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
chat_template=ChatPromptTemplate.from_messages({
    ('system','You are my {domain}.'),
    ('human','Your task is to explain me about {task}.')
})
prompt=chat_template.invoke({
    "domain":"tutor",
    "task":"langchain"
})
print(prompt)