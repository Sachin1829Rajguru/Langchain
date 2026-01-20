from langchain_community.retrievers import WikipediaRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
retriever=WikipediaRetriever(top_k_results=8, language="en")
embedding=HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
doc1=retriever.invoke("How USSR disintegrated?")
doc2=retriever.invoke("What is LangChain?")
docs=doc1+doc2
vector_store = Chroma.from_documents(
    docs,                 
    embedding,            
    collection_name="sample"
)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
query = "What is Langchain used for?"
results = retriever.invoke(query)
for i, doc in enumerate(results):
    print(f"Result {i+1}:\n{doc.metadata['source']}\n")
