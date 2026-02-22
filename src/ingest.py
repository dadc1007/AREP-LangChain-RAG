import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec


def ensure_index(pc: Pinecone, index_name: str, cloud: str, region: str) -> None:
    existing = [index_info["name"] for index_info in pc.list_indexes()]
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )


def load_documents(data_dir: Path):
    documents = []
    for file_path in data_dir.glob("*.txt"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        documents.extend(loader.load())
    return documents


def main():
    load_dotenv()

    required = [
        "PINECONE_API_KEY",
        "PINECONE_INDEX_NAME",
        "PINECONE_CLOUD",
        "PINECONE_REGION",
    ]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise ValueError(f"Missing env vars: {', '.join(missing)}")

    index_name = os.environ["PINECONE_INDEX_NAME"]
    cloud = os.environ["PINECONE_CLOUD"]
    region = os.environ["PINECONE_REGION"]

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    ensure_index(pc, index_name, cloud, region)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    index = pc.Index(index_name)
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)

    data_dir = Path(__file__).resolve().parent.parent / "data"
    raw_documents = load_documents(data_dir)
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(raw_documents)

    vectorstore.add_documents(chunks)

    print(f"Indexed {len(chunks)} chunks into Pinecone index '{index_name}'.")


if __name__ == "__main__":
    main()
