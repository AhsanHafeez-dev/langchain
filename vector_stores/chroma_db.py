from langchain_google_genai import GoogleGenerativeAIEmbeddings
# import faiss
# from langchain_community.docstore.in_memory import InMemoryDocstore
# from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv
load_dotenv()
from langchain_chroma import Chroma

from langchain.schema import Document 
embeddings=GoogleGenerativeAIEmbeddings(model='models/gemini-embedding-001')


doc1 = Document(
        page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.",
        metadata={"team": "Royal Challengers Bangalore"}
    )
doc2 = Document(
        page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
        metadata={"team": "Mumbai Indians"}
    )
doc3 = Document(
        page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
        metadata={"team": "Chennai Super Kings"}
    )
doc4 = Document(
        page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
        metadata={"team": "Mumbai Indians"}
    )
doc5 = Document(
        page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
        metadata={"team": "Chennai Super Kings"}
    )

# index=faiss.IndexFlatL2(len(embeddings.embed_query("hello world")))

docs=[doc1,doc2,doc3,doc4,doc5]

# vector_store=FAISS(
#         embedding_function=embeddings,
#         index=index,
#         docstore=InMemoryDocstore(),
#         index_to_docstore_id={}
# )

vector_store=Chroma(
    embedding_function= GoogleGenerativeAIEmbeddings(model='models/gemini-embedding-001'),
    persist_directory='chroma_db',
    collection_name='sample'
)

ids=vector_store.add_documents(docs)

print(f"\nIDS : {ids}")

get=vector_store.get(include=['embeddings','documents','metadatas'])
print(f"\nALL DOCUMENTS : {get}")

query='who among these are bowler'
similar=vector_store.similarity_search(query='who among these are bowler',k=2)
print(f"\nquery : {query} \nresult : {similar} ")

scores=vector_store.similarity_search_with_score(query='who among these are bowler',k=2)
print(f"\n scores : {scores}")

filtered_documents=vector_store.similarity_search_with_score(
    query=" ",
    filter={"team": "Chennai Super Kings"}
)
print(f"\n filtered documents : {filtered_documents}")

updated_doc1 = Document(
    page_content="Virat Kohli, the former captain of Royal Challengers Bangalore (RCB), is renowned for his aggressive leadership and consistent batting performances. He holds the record for the most runs in IPL history, including multiple centuries in a single season. Despite RCB not winning an IPL title under his captaincy, Kohli's passion and fitness set a benchmark for the league. His ability to chase targets and anchor innings has made him one of the most dependable players in T20 cricket.",
    metadata={"team": "Royal Challengers Bangalore"}
)

vector_store.update_document(document_id=ids[0],document= updated_doc1)
get=vector_store.get(include=['embeddings','documents','metadatas'])
print(f"ALL DOCUMENTS(UPDATED) : {get}")

vector_store.delete (ids=[ids[0]])
get=vector_store.get(include=['embeddings','documents','metadatas'])
print(f"ALL DOCUMENTS(DELETED) : {get}")