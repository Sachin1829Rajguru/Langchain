from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda,RunnablePassthrough,RunnableParallel
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
embedding=HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
def format_docs(retrieved_docs):
   context_text = "\n".join(doc.page_content for doc in retrieved_docs)
   return context_text
video_id="bxFQvOyTolg"
try:
   ytt_api = YouTubeTranscriptApi()
   transcript = ytt_api.fetch(video_id,languages=['en'])
   transcript_text = " ".join(t.text for t in transcript)
except TranscriptsDisabled:
    print("Transcripts are disabled for this video.")
spiltter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
chunks=spiltter.create_documents([transcript_text])
vector_store=FAISS.from_documents(chunks,embedding)
retriever = vector_store.as_retriever(
    search_type="similarity", search_kwargs={"k": 4}
)
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.
      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)
question = input("Ask a question about the video: ")
parallel_chain=RunnableParallel(
   {
   'context': retriever | RunnableLambda(format_docs),
   'question': RunnablePassthrough()
   }
)
parser=StrOutputParser()
final_chain=parallel_chain | prompt | model | parser
result=final_chain.invoke(question)
print("Answer:",result)