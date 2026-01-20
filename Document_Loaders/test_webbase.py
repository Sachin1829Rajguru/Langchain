from langchain_community.document_loaders import WebBaseLoader
url='https://en.wikipedia.org/wiki/Narendra_Modi' 
loader=WebBaseLoader(url)
docs=loader.load()
print(len(docs))
print(type(docs))
print(docs[0].metadata)
print(docs[0].page_content)
