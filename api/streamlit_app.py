import requests
import streamlit as st


st.set_page_config(
    page_title="Diabetes Nursing Assistant",
    page_icon="assistant_icon.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL = "http://127.0.0.1:8000"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def check_api_health() -> bool:
    """Return whether the adapter_full API is available."""
    try:
        return requests.get(f"{API_BASE_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def query_api(question: str) -> dict:
    """Submit a question to the adapter_full workflow API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/query", json={"question": question}, timeout=60
        )
        if response.status_code == 200:
            return response.json()
        return {
            "error": True,
            "message": f"API Error: {response.status_code}",
            "detail": response.text,
        }
    except requests.exceptions.Timeout:
        return {
            "error": True,
            "message": "Request timed out. The query is taking too long to process.",
        }
    except requests.RequestException as exc:
        return {"error": True, "message": f"Connection error: {exc!s}"}


def format_citation(citation: dict) -> str:
    """Format graph and vector citations for display."""
    icon = {"vector": "📄", "graph": "🔗"}.get(
        citation.get("source_type", "unknown"), "📌"
    )
    return f"{icon} **[{citation['id']}]** {citation['label']}"


def format_router_info(metadata: dict) -> str:
    """Format the adapter_full retrieval decision."""
    choice = metadata.get("router_choice", "unknown")
    icon = {"graph": "🔗", "vector": "📄", "both": "🔗📄"}.get(choice, "🤖")
    return f"{icon} **{choice.upper()}**"


def render_metadata(metadata: dict) -> None:
    """Render workflow metadata returned by adapter_full."""
    with st.expander("🔍 Details", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Router Decision:** {format_router_info(metadata)}")
            st.caption(metadata.get("router_reasoning", "N/A"))
        with col2:
            st.markdown(
                "**Hallucination Check:** "
                f"{metadata.get('hallucination_score', 'N/A')}"
            )

        st.markdown("**Execution Flow:**")
        st.caption(" → ".join(metadata.get("agents_executed", [])))


with st.sidebar:
    st.title("Settings and Information")
    st.markdown("---")

    if check_api_health():
        st.success("System Ready")
        system_ready = True
    else:
        st.error("API Offline")
        st.warning("Start the API server:\n```bash\npython api/main.py\n```")
        system_ready = False

    st.markdown("---")
    if st.button("New Conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()
    if st.button("Clear History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    with st.expander("ℹ️ System Information"):
        st.markdown("""
        **Knowledge Sources:**
        - Neo4j Knowledge Graph
        - Qdrant Vector Database

        **Workflow Nodes:**
        1. Router
        2. Graph Retriever
        3. Vector Retriever
        4. Synthesizer
        5. Hallucination Grader
        6. Refiner
        7. Citation Agent
        """)

    st.caption(f"API: {API_BASE_URL}")


st.title("Type 2 Diabetes Management Assistant")
st.markdown("*Multi-source evidence-based nursing guidance*")

if not system_ready:
    st.error("⚠️ **System not ready.** Please start the API server first.")
    st.stop()

if not st.session_state.chat_history:
    st.markdown("""
    Ask about diabetes medications, clinical protocols, or evidence-based guidance.
    Answers are generated from graph and vector evidence and include references.
    """)

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if "metadata" in message:
                render_metadata(message["metadata"])
            if message.get("citations"):
                with st.expander(f"📚 References ({len(message['citations'])})"):
                    for citation in message["citations"]:
                        st.markdown(format_citation(citation))


if prompt := st.chat_input(
    "Ask me about diabetes nursing care...", disabled=not system_ready
):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            response_data = query_api(prompt)

        if response_data.get("error"):
            error_message = f"**Error:** {response_data.get('message', 'Unknown error')}"
            st.error(error_message)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": error_message}
            )
        else:
            answer = response_data.get("answer", "No answer received")
            citations = response_data.get("citations", [])
            metadata = response_data.get("metadata", {})

            st.markdown(answer)
            render_metadata(metadata)
            if citations:
                with st.expander(f"📚 References ({len(citations)})"):
                    for citation in citations:
                        st.markdown(format_citation(citation))

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                    "metadata": metadata,
                }
            )


st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888;'>"
    "🩺 Diabetes Nursing GraphRAG | Powered by Neo4j, Qdrant & LangGraph | "
    f"Messages: {len(st.session_state.chat_history)}"
    "</div>",
    unsafe_allow_html=True,
)
