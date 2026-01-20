from langchain_community.document_loaders import PlaywrightURLLoader
loader = PlaywrightURLLoader(
    urls=["https://www.linkedin.com/in/cwswastik/"],
    headless=False
)
docs = loader.load()
print(len(docs))
print(type(docs))
print(docs[0].page_content)
print(docs[0].metadata)