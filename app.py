import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langsmith import traceable


try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


def load_env_file(env_path: Path = Path(".env")) -> None:
    if load_dotenv is not None:
        load_dotenv()
        return

    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


load_env_file()

DATA_DIR = Path("data")
AZURE_MODEL = "gpt-4o"
MAX_HISTORY_TURNS = 5


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    text = text.strip()

    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)

    return chunks



@traceable(name="load_documents")
def load_documents() -> list[Document]:
    documents = []

    for path in sorted(DATA_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        documents.append(Document(page_content=text, metadata={"source": str(path)}))

    return documents


@traceable(name="split_documents")
def split_documents(documents: list[Document]) -> list[Document]:
    chunks = []

    for doc in documents:
        for index, chunk in enumerate(chunk_text(doc.page_content)):
            chunks.append(
                Document(
                    page_content=chunk,
                    metadata={"source": doc.metadata["source"], "chunk": index},
                )
            )

    return chunks


@traceable(name="build_retriever")
def build_retriever(chunks: list[Document]):
    embeddings = AzureOpenAIEmbeddings(
        model=os.getenv("AZURE_EMBEDDING_DEPLOYMENT", ""),
        api_version="2024-02-01",
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 3})


@traceable(name="retrieve_context")
def retrieve_context(retriever, question: str) -> list[Document]:
    return retriever.invoke(question)


def build_rag_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful HR assistant.\n"
                "Answer only from the provided context.\n"
                'If the answer is not in the context, say "I could not find that in the policy documents."\n'
                "Keep the answer short and presentation-friendly.\n\n"
                "Context:\n{context}",
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )
    llm = AzureChatOpenAI(
        azure_deployment=AZURE_MODEL,
        api_version="2024-12-01-preview",
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
    )
    return prompt | llm | StrOutputParser()


def _trim_history(chat_history: list) -> list:
    """Keep only the last MAX_HISTORY_TURNS pairs of messages."""
    if len(chat_history) <= MAX_HISTORY_TURNS * 2:
        return chat_history
    return chat_history[-(MAX_HISTORY_TURNS * 2):]


@traceable(name="answer_question")
def answer_question(chain, retriever, question: str, chat_history: list | None = None):
    docs = retrieve_context(retriever, question)
    context = "\n\n".join(doc.page_content for doc in docs)
    history = _trim_history(chat_history or [])

    try:
        answer = chain.invoke(
            {"question": question, "context": context, "chat_history": history}
        )
    except Exception as exc:
        print(f"[ERROR] LLM call failed: {exc}")
        answer = "I could not find that in the policy documents."

    return answer, docs


def main():

    print("Starting RAG demo...")
    print(f"Model: {AZURE_MODEL}")

    documents = load_documents()
    print(f"Loaded {len(documents)} source documents")

    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    retriever = build_retriever(chunks)
    print("Retriever: FAISS vector store")

    rag_chain = build_rag_chain()
    print("LLM mode: Azure OpenAI via LangChain")

    sample_questions = [
        "How many annual leave days do employees get per year?",
        "What is the maternity leave policy?",
        "What are the standard working hours?",
    ]

    chat_history: list = []

    print("\nRunning sample questions...\n")
    for question in sample_questions:
        answer, docs = answer_question(rag_chain, retriever, question, chat_history)
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))
        sources = sorted({Path(doc.metadata.get("source", "")).name for doc in docs})
        print(f"Question: {question}")
        print(f"Answer: {answer}")
        print(f"Sources: {', '.join(sources)}")
        print("-" * 60)

    print("\nInteractive mode. Type 'exit' to stop.\n")
    while True:
        question = input("Ask a question: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Done.")
            break
        if not question:
            continue

        answer, docs = answer_question(rag_chain, retriever, question, chat_history)
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))
        sources = sorted({Path(doc.metadata.get("source", "")).name for doc in docs})
        print(f"Answer: {answer}")
        print(f"Sources: {', '.join(sources)}\n")


if __name__ == "__main__":
    main()
