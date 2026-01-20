from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.documents import Document
from langchain_core.runnables import RunnableSequence
from langchain_community.document_loaders import TextLoader
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
prompt=PromptTemplate(
    template="Write the name of 10 people associated with this article: {article}", input_variables=["article"]
)
parser=StrOutputParser()
# with open("Document_Loaders/file1.txt", "r", encoding="utf-8") as f:
#     content = f.read()
# documents = [Document(page_content=content, metadata={})]
loader=TextLoader("Document_Loaders/file1.txt", encoding="utf-8")
documents=loader.load()
chain=RunnableSequence(prompt, model, parser)
result=chain.invoke({"article": documents[0].page_content})
print(result)
chain.get_graph().print_ascii()
