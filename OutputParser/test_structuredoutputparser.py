from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StructuredOutputParser, ResponseSchema
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)

schema=[
    ResponseSchema(name="History"),
    ResponseSchema(name="General satellite programmes"),
    ResponseSchema(name="Launch vehicles"),
    ResponseSchema(name="Human spaceflight programme"),
    ResponseSchema(name="Extraterrestrial exploration")
]
parser=StructuredOutputParser.from_response_schemas(schema)
template=PromptTemplate(
    template='Provide detailed information about : {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)
chain=template | model | parser
result=chain.invoke({'topic':'ISRO'})
print(result)