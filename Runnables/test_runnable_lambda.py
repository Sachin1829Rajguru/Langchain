from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableSequence,RunnablePassthrough,RunnableLambda
load_dotenv()
def word_count(text) :
    return len(text.split())
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
prompt1=PromptTemplate(
    template="Generate a short intro of any one player of given sports of given country: {sports} {country}", input_variables=["sports","country"]
)
parser=StrOutputParser()
player_intro_chain=RunnableSequence(prompt1,model,parser)
intro_count_chain=RunnableParallel({
    'intro' : RunnablePassthrough(),
    'intro_count' : RunnableLambda(word_count)
})
full_chain=RunnableSequence(player_intro_chain,intro_count_chain)
result=full_chain.invoke({"sports": "shooting",
                          "country": "India"})
final_result="""{} {}""".format(result['intro'],f"(Word Count: {result['intro_count']})")
print(final_result)
full_chain.get_graph().print_ascii()