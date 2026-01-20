from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
chat_template=ChatPromptTemplate([
    ('system','You are a helpful chat {domain}.'),
    MessagesPlaceholder(variable_name="history"),
    ('human','{query}')
])
history=[]
with open('chathistory.txt') as f:
    history.extend(f.readlines())
print(history)
prompt=chat_template.invoke({
    "domain":"assistant",
    "history":history,
    "query":"Where is my refund?"
})
print(prompt)