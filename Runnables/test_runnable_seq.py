from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables import RunnableSequence
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
prompt=PromptTemplate(
    template="Write 5 lines about {topic} in pointwise format.", input_variables=["topic"]
)
parser=StrOutputParser()
chain =RunnableSequence(prompt,model,parser)
result=chain.invoke({"topic": "Cricket"})
print(result)
chain.get_graph().print_ascii()