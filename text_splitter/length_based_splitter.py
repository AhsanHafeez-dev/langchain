from langchain.text_splitter import CharacterTextSplitter 
from langchain_community.document_loaders import PyPDFLoader

loader=PyPDFLoader(file_path='dl-curriculum.pdf')
docs=loader.load()
print(len(docs))
splitter=CharacterTextSplitter(chunk_size=100,chunk_overlap=0)
docs=splitter.split_documents(documents=docs)

print(len(docs))  

