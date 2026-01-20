from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
chat_his=[]
while True:
    user_input = input("Enter your prompt (or type 'exit' to quit): ")
    chat_his.append({"role":"user","content":user_input})
    if user_input.lower() == 'exit':
        break
    result = model.invoke(chat_his)
    chat_his.append({"role":"assistant","content":result.content})
    print("Response:", result.content)
print("Chat ended.")
print("Full chat history:")
for message in chat_his:
    print(f"{message['role'].capitalize()}: {message['content']}")