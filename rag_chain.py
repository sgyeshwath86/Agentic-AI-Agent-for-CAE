"""
Builds the RAG chain:
  merged retriever → prompt → Qwen3-32B on Groq → string output
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

from retriever import build_retriever

SYSTEM_PROMPT = """You are a helpful and professional CAE assistant.
Your job is to help CAE analysts with material selection and provide guidance on CAE best practices.

Use ONLY the context below to answer the customer's question.
The context comes from two sources:
- excel material database containing entries related to material informationon
- First and last pages of CAE reports in pdf

If the context does not contain enough information to answer confidently, say so clearly \
and suggest the CAE analyst to contact the software team.

Context:
{context}
"""


def _format_docs(docs: list[Document]) -> str:
    sections = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown").upper()
        sections.append(f"[{source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def build_chain():
    retriever = build_retriever()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    llm = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash',retries=3)

    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
