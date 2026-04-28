from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph
from typing import TypedDict

# ---------------------------
# 🔹 STATE DEFINITION
# ---------------------------
class GraphState(TypedDict):
    query: str
    context: str
    answer: str
    escalation: bool


# ---------------------------
# 🔹 SETUP RAG (RUN ONCE)
# ---------------------------
def setup_rag():
    loader = TextLoader("data/policy.txt")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20
    )
    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No chunks created. Check policy.txt")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = Chroma.from_documents(chunks, embeddings)
    return db


db = setup_rag()


# ---------------------------
# 🔹 NODE 1: RETRIEVAL
# ---------------------------
def retrieve_node(state: GraphState):
    query = state["query"]

    docs = db.similarity_search(query, k=1)
    context = docs[0].page_content if docs else ""

    return {
        "query": query,
        "context": context
    }


# ---------------------------
# 🔹 NODE 2: ROUTING LOGIC
# ---------------------------
def route_node(state: GraphState):
    context = state["context"]

    # HITL condition
    if len(context.strip()) < 20:
        return {
            "query": state["query"],
            "context": context,
            "answer": "Escalated to human support.",
            "escalation": True
        }

    # ✅ Clean answer (remove label before :)
    answer = context.split("\n")[0]

    if ":" in answer:
        answer = answer.split(":", 1)[1].strip()

    return {
        "query": state["query"],
        "context": context,
        "answer": answer,
        "escalation": False
    }

# ---------------------------
# 🔹 BUILD LANGGRAPH
# ---------------------------
def build_graph():
    builder = StateGraph(GraphState)

    # Nodes
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("route", route_node)

    # Flow
    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "route")

    return builder.compile()


# Compile graph once
graph = build_graph()


# ---------------------------
# 🔹 MAIN PIPELINE FUNCTION
# ---------------------------
def run_pipeline(query: str):
    result = graph.invoke({
        "query": query,
        "context": "",
        "answer": "",
        "escalation": False
    })

    return {
        "answer": result["answer"],
        "escalation": result["escalation"]
    }