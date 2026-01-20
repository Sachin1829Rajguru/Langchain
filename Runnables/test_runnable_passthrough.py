from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableSequence,RunnablePassthrough
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
prompt1=PromptTemplate(
    template="Generate only one player name of given sports of given country: {sports} {country}", input_variables=["sports","country"]
)
prompt2=PromptTemplate(
    template="Generate a short intro of given player in passage format: {player}", input_variables=["player"]
)
parser=StrOutputParser()
player_name_chain=RunnableSequence(prompt1,model,parser)
player_intro_chain=RunnableParallel({
    'player_name' : RunnablePassthrough(),
    'intro' : RunnableSequence(prompt2,model,parser)
})
full_chain=RunnableSequence(player_name_chain,player_intro_chain)
result=full_chain.invoke({"sports": "tennis",
                          "country": "India"})
print(result['player_name'])
print("\n")
print(result['intro'])
full_chain.get_graph().print_ascii()