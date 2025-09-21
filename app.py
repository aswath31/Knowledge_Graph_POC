import os
import streamlit as st
from rag_query import answer_query
from pyvis.network import Network
import tempfile
import pandas as pd
from datetime import datetime

st.set_page_config(page_title="Research Paper Explorer", layout="wide")
st.title("📚 Research Paper Explorer (RAG + Knowledge Graph + NVIDIA NIM)")

st.markdown(
    "Ask a research question, explore relevant papers and concepts, and view an **interactive knowledge graph with clickable paper links**."
)

LOG_FILE = "query_logs.csv"
if st.sidebar.button("Show last 5 queries"):
    if os.path.exists(LOG_FILE):
        st.sidebar.dataframe(pd.read_csv(LOG_FILE).tail(5))
    else:
        st.sidebar.info("No queries logged yet.")

# Query input form
with st.form("query_form"):
    query = st.text_area("Enter your research question", placeholder="e.g., low-resource NER in medical texts")
    top_k = st.number_input("Number of top papers to retrieve", value=5, min_value=1, max_value=20)
    submitted = st.form_submit_button("Search & Generate Answer 🚀")

if submitted:
    if not query.strip():
        st.error("Please enter a research question.")
    else:
        st.info("Fetching relevant papers, building knowledge graph, and generating answer...")
        try:
            out = answer_query(query, k=top_k)

            # 🔹 AI-generated answer
            st.markdown("### 🔹 AI-generated Answer")
            st.info(out["nim_response"])

            # 📄 Top papers
            st.markdown("### 📄 Top Papers Retrieved")
            for p in out["top_papers"]:
                link = p.get("url", f"http://arxiv.org/abs/{p['id']}")
                st.markdown(f"- **[{p['title']}]({link})** (id: {p['id']})")

            # 🧩 Key concepts
            if out["concepts"]:
                st.markdown("### 🧩 Key Concepts from Knowledge Graph")
                st.write(out["concepts"])

            # 📑 Related papers
            if out["related_papers"]:
                st.markdown("### 📑 Related Papers via KG")
                st.write(out["related_papers"])

            # 🌐 Interactive KG visualization
            if out["concepts"] or out["related_papers"]:
                st.markdown("### 🌐 Interactive Knowledge Graph")

                net = Network(
                    height="600px",
                    width="100%",
                    bgcolor="#222222",
                    font_color="white",
                    notebook=False
                )

                # Physics tuning for better layout
                net.force_atlas_2based(
                    gravity=-50,
                    central_gravity=0.01,
                    spring_length=120,
                    spring_strength=0.05,
                    damping=0.9,
                    overlap=0
                )

                # Add top papers
                for paper in out["top_papers"]:
                    url = paper.get("url", f"http://arxiv.org/abs/{paper['id']}")
                    net.add_node(
                        paper["id"],
                        label=paper["title"][:40] + "...",
                        color="lightblue",
                        shape="ellipse",
                        title=f"<b>{paper['title']}</b><br><a href='{url}' target='_blank'>Open</a>"
                    )

                # Add concepts
                for concept in out["concepts"]:
                    net.add_node(
                        concept,
                        label=concept[:30],
                        color="orange",
                        shape="box",
                        title=f"<b>{concept}</b>"
                    )

                # Connect top papers to concepts
                for paper in out["top_papers"]:
                    for concept in out["concepts"]:
                        net.add_edge(paper["id"], concept, color="gray")

                # Add related papers
                for rp in out["related_papers"]:
                    url = f"http://arxiv.org/abs/{rp}"
                    net.add_node(
                        rp,
                        label=rp,
                        color="lightgreen",
                        shape="ellipse",
                        title=f"<b>Related Paper</b>: {rp}<br><a href='{url}' target='_blank'>Open</a>"
                    )
                    for concept in out["concepts"]:
                        net.add_edge(rp, concept, color="gray")

                # Render graph
                with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp_file:
                    net.save_graph(tmp_file.name)
                    st.components.v1.html(open(tmp_file.name, "r").read(), height=600)

            # Log query
            log_entry = pd.DataFrame({
                "timestamp": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                "query": [query],
                "nim_response": [out["nim_response"]]
            })
            if os.path.exists(LOG_FILE):
                existing = pd.read_csv(LOG_FILE)
                updated = pd.concat([existing, log_entry], ignore_index=True)
            else:
                updated = log_entry
            updated.to_csv(LOG_FILE, index=False)

        except Exception as e:
            st.error(f"Error: {str(e)}")
