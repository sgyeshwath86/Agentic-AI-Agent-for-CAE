"""
Ingests material excel into the 'mat_excel' Chroma collection.
Run once (or whenever the excel file changes): python ingest_excel.py
"""
import os
import pandas as pd
import chromadb
from pandas import col
from sentence_transformers import SentenceTransformer
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


CHROMA_DIR = "chroma_excel"
COLLECTION  = "mat_excel"
EXCEL_FILE    = os.path.join("data", "MaterialDatabase.xlsx")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


model = SentenceTransformer(EMBED_MODEL)
client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_or_create_collection(name=COLLECTION)
def main():


    df = pd.read_excel(EXCEL_FILE,engine='openpyxl')

    print(f"Rows loaded from Excel: {len(df)}")

    documents = []
    metadatas = []
    ids = []

    for idx,row in df.iterrows():
        row = row.fillna("")  # Fill NaN values with empty strings
        document = "\n".join(
            [f"{col}: {row[col]}"
            for col in df.columns
            if str(row[col]).strip()!=""
            ]
            )
        metadata = {
            str(col): str(row[col])
            for col in df.columns
            if str(row[col]).strip()!=""
        }
        documents.append(document)
        metadatas.append(metadata)
        ids.append(f"material_{idx}")
    # Generate embeddings for the documents
    print("Initialising embedding model...")
    embeddings = model.encode(
        documents, 
        show_progress_bar=True,
        convert_to_numpy=True
        ).tolist()
    # Store the documents, embeddings, and metadata in the Chroma collection
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    print(f"Ingested {len(documents)} documents into the Chroma collection '{COLLECTION}'.")

if __name__ == "__main__":
    main()
