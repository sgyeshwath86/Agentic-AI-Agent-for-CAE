"""
Builds a merged retriever across all two Chroma collections:
  - excel material database    : Entries containing material information (ingested from Excel)
  - pdf reports  : First and last pages of CAE reports (RecursiveCharacterTextSplitter applied at ingest)
"""
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda
from langchain_core.documents import Document

# CHROMA_DIR  = "chroma_store"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_retriever(
    k_excel: int = 3,
    k_pdf: int = 3,
    
) -> RunnableLambda:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    excel_store = Chroma(
        collection_name="mat_excel",
        embedding_function=embeddings,
        persist_directory="chroma_excel",
    )
    pdf_store = Chroma(
        collection_name="pdf_reports",
        embedding_function=embeddings,
        persist_directory="chroma_pdfs",
    )
    

    excel_retriever     = excel_store.as_retriever(search_kwargs={"k": k_excel})
    pdf_retriever = pdf_store.as_retriever(search_kwargs={"k": k_pdf})
    

    def retrieve(query: str) -> list[Document]:
        return (
            excel_retriever.invoke(query)
            + pdf_retriever.invoke(query)
            
        )

    return RunnableLambda(retrieve)
