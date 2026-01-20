from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
embedding=HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
docs = [
    Document(page_content="LangChain is a Python framework used to build applications with large language models."),
    Document(page_content="The LangChain library helps developers integrate LLMs into pipelines and workflows."),
    Document(page_content="LangChain provides tools for chaining multiple LLM calls and managing memory."),
    Document(page_content="Using LangChain, you can combine LLMs with external data sources for retrieval-augmented generation."),
    Document(page_content="LangChain simplifies building agents, chatbots, and custom applications powered by LLMs."),
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]
vector_store = FAISS.from_documents(docs, embedding)
query = "What is LangChain?"
retriver = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 8, "fetch_k": 11})
results = retriver.invoke(query)
for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)