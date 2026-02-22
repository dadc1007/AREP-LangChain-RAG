import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def main():
    load_dotenv()

    required = ["GROQ_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_NAME"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise ValueError(f"Missing env vars: {', '.join(missing)}")

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(os.environ["PINECONE_INDEX_NAME"])

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_template(
        """
You are a RAG assistant.
Use only the provided context, but write the answer in your own words.
Do not copy long phrases from context (avoid quoting 8+ consecutive words).
Synthesize and summarize instead of repeating verbatim.
If context is insufficient, say you do not have enough information.

Question: {question}
Context:
{context}

Answer:
""".strip()
    )

    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    question = input("Write your question: ").strip()
    answer = rag_chain.invoke(question)

    print("\n=== RAG Answer ===")
    print(answer)


if __name__ == "__main__":
    main()
