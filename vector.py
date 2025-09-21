from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
import os
from langchain_core.documents import Document
import pandas as pd

df = pd.read_csv(r"D:\Rag\local-ai-agent\realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"
is_add_documents =  not os.path.exists(db_location) #if db_loc exists dont add again

if is_add_documents:
    documents = []
    ids = []
    
    for i , row in df.iterrows():
        document = Document(
            page_content = row["Title"] + " " + row["Review"],
            metadata = {
                "ratings" : row["Rating"],
                "date" : row["Date"]
            },
            id = str(i)      
        )
        ids.append(str(i))
        documents.append(document)
        
    vector_store = Chroma(
        collection_name="restaurant_reviews",
        persist_directory=db_location,
        embedding_function=embeddings
    )
    
    if is_add_documents:
        vector_store.add_documents(documents=documents,ids=ids)
        
    retriver = vector_store.as_retriever(
        search_kwargs = {"k":3}  #search for 3 similar documents
    )
    
