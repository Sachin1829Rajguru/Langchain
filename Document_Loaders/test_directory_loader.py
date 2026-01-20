from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
from sklearn.pipeline import islice
loader=DirectoryLoader(
    path='book_folder',
    glob='*.pdf',
    loader_cls=PyPDFLoader
)
docs=next(islice(loader.lazy_load(), 477, 478))
print(docs.metadata)
print(docs.page_content)