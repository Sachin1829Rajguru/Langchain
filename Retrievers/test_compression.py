from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
embedding=HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
docs = [
    Document(
        page_content=(
            """The Grand Canyon is one of the most visited natural wonders in the world.
            It was carved by the Colorado River over millions of years.
            Photosynthesis is the process by which green plants convert sunlight into energy.
            This process primarily occurs in the chloroplasts of plant cells.
            Millions of tourists travel to see the canyon every year.
            The rocks exposed in the canyon reveal Earth's geological history."""
        ),
        metadata={"source": "Doc1"}
    ),

    Document(
        page_content=(
            """In medieval Europe, castles were built primarily for defense and power.
            They often featured moats, drawbridges, and tall stone walls.
            The chlorophyll pigment in plant cells captures sunlight during photosynthesis.
            This energy is later converted into chemical energy in the form of glucose.
            Knights wore heavy metal armor, which limited mobility in battle.
            Siege weapons like trebuchets were used to breach castle walls."""
        ),
        metadata={"source": "Doc2"}
    ),

    Document(
        page_content=(
            """Basketball was invented by Dr. James Naismith in the late 19th century.
            The game was originally played with a soccer ball and peach baskets.
            Regular physical activity like basketball improves cardiovascular health.
            Photosynthesis has no direct role in animal metabolism.
            Today, the NBA is a global sports league with millions of fans."""
        ),
        metadata={"source": "Doc3"}
    ),

    Document(
        page_content=(
            """The history of cinema began in the late 1800s with silent films.
            Early filmmakers relied on visual storytelling without spoken dialogue.
            Thomas Edison was among the pioneers of motion picture technology.
            Photosynthesis does not occur in animal cells because they lack chloroplasts.
            Modern filmmaking involves complex CGI, digital cameras, and sound design.
            Film studios now use AI tools for editing and visual effects."""
        ),
        metadata={"source": "Doc4"}
    )
]
vector_store = FAISS.from_documents(docs, embedding)
query = "What is Photosynthesis?"
base_retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
compressor=LLMChainExtractor.from_llm(model)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)
rresults=compression_retriever.invoke(query)
for i, doc in enumerate(rresults):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)
