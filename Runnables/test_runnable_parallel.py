from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableSequence
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
prompt1=PromptTemplate(
    template="Generate a short intro of any tennis player of given nation: {nation}", input_variables=["nation"]
)
prompt2=PromptTemplate(
    template="Generate a short intro of any swimming player of given nation: {nation}", input_variables=["nation"]
)
parser=StrOutputParser()
parallel_chain=RunnableParallel({
    'tennis_player' : RunnableSequence(prompt1,model,parser),
    'swimming_player' : RunnableSequence(prompt2,model,parser)
})
result=parallel_chain.invoke({"nation": "America"})
print(result['tennis_player'])
print("\n")
print(result['swimming_player'])
parallel_chain.get_graph().print_ascii()