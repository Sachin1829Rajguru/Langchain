# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
# from dotenv import load_dotenv
# load_dotenv()
# llm=HuggingFaceEndpoint(
# repo_id="mistralai/Devstral-Small-2-24B-Instruct-2512",
# task="text-generation"
# )
# model=ChatHuggingFace(llm=llm)
# result=model.invoke("What is the capital of France?")
# print(result.content)
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
print(llm.invoke("A number is multiplied by 3, then 12 is added to the result.The final value obtained is 45.").content)
