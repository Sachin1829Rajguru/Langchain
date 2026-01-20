from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import  HumanMessage, SystemMessage, AIMessage
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
chat_his=[
    SystemMessage(content="You are my tutor."),
]
while True:
    user_input = input("Enter your prompt (or type 'exit' to quit): ")
    chat_his.append(HumanMessage(content=user_input))
    if user_input.lower() == 'exit':
        break
    result = model.invoke(chat_his)
    chat_his.append(AIMessage(content=result.content))
    print("Response:", result.content)
print("Chat ended.")
print("Full chat history:")
print(chat_his)