from langchain_community.document_loaders import DirectoryLoader , PyPDFLoader

loader = DirectoryLoader(
    path='books',
    glob='*.pdf',
    loader_cls=PyPDFLoader 
)

# docs=loader.load()
docs=loader.lazy_load()

# print(docs[24].page_content)
# print(len(docs))

for doc in docs:
    print(doc.metadata)