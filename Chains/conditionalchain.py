from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers  import StrOutputParser,PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from langchain_core.runnables import RunnableBranch , RunnableLambda
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
parser1=StrOutputParser()
class Feedback(BaseModel):
   sentiment: Literal["Positive", "Negative"] = Field(description="The sentiment of the feedback of any given product")

parser2=PydanticOutputParser(pydantic_object=Feedback)
prompt1=PromptTemplate(
   template="Classify the following product review: {review} \n {format instructions}", 
   input_variables=["review"],
   partial_variables={"format instructions": parser2.get_format_instructions()}
)
classification_chain=prompt1 | model | parser2
prompt2=PromptTemplate(
  template='Write an appropriate response to this positive feedback \n {review}',
  input_variables=['review']
)
prompt3=PromptTemplate(
  template='Write an appropriate response to this negative feedback \n {review}',
  input_variables=['review']
)
conditional_chain = RunnableBranch(
    (lambda x:x.sentiment == 'Positive', prompt2 | model | parser1),
    (lambda x:x.sentiment == 'Negative', prompt3 | model | parser1),
    RunnableLambda(lambda x: "could not find sentiment")
)

chain=classification_chain | conditional_chain
review="""
OnePlus Nord CE 5 delivers clean software and reliable everyday performance,
but occasional heating under load and average audio keep it from being a standout. 
Worth considering with caveats.
"""
result=chain.invoke({"review":review})
print(result)
chain.get_graph().print_ascii()