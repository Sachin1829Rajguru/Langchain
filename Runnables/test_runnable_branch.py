from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableSequence,
    RunnableLambda,
    RunnableBranch
)
import random
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
prompt1 = PromptTemplate(
    template="Generate a short intro on any one Indian cricketer:",
    input_variables=[]
)
prompt2 = PromptTemplate(
    template="Generate a short intro on any one world famous football player:",
    input_variables=[]
)
parser = StrOutputParser()
random_number_chain = RunnableLambda(lambda _: random.randint(1, 200))
intro_chain = RunnableBranch(
    (
        lambda x: x <= 50,
        RunnableSequence(
            RunnableLambda(lambda _: {}),
            prompt1,
            model,
            parser
        )
    ),
    (
        lambda x: x <= 100,
        RunnableSequence(
            RunnableLambda(lambda _: {}),
            prompt2,
            model,
            parser
        )
    ),
    RunnableLambda(lambda x: f"No intro generated. Random number was {x}.")
)
full_chain = random_number_chain|intro_chain
result = full_chain.invoke(None)
print(result)
full_chain.get_graph().print_ascii()
