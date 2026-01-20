from langchain_huggingface import HuggingFaceEmbeddings
embedding=HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
docs=[
    "Virat Kohli is a great cricketer.",
    "The capital of India is New Delhi.",
    "Langchain is a framework for developing applications powered by language models."
]
result=embedding.embed_documents(docs)
print(str(result))