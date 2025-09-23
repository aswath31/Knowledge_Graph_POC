import streamlit as st
import pandas as pd
import PyPDF2
import requests
import numpy as np
import logging
import faiss
from faiss_manager import FAISSManager
from rag_query import answer_query, set_faiss_index
from io import StringIO
from neo4j import GraphDatabase
from pyvis.network import Network
import streamlit.components.v1 as components
from openai import OpenAI

# ---------------- Logging Config ----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ---------------- Neo4j Config ----------------
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "test1234"
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))

# ---------------- FAISS Manager ----------------
faiss_mgr = FAISSManager(index_path="faiss.index", id_map_path="id_map.json")
set_faiss_index(faiss_mgr, faiss_mgr.get_all_ids())
logging.info(f"FAISS index set with {len(faiss_mgr.ids)} documents")

# ---------------- Streamlit Config ----------------
st.set_page_config(page_title="Knowledge Graph Q&A", page_icon="🧠", layout="wide")
st.title("🧠 Knowledge Graph Q&A")
st.markdown("Upload documents or CSVs, ask questions, and get answers!")

# ---------------- Utility Functions ----------------
def chunk_texts(texts, chunk_size=50):
    chunks = []
    for t in texts:
        words = t.split()
        for i in range(0, len(words), chunk_size):
            chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

# ---------------- Neo4j Ingestion ----------------
def ingest_to_neo4j(file_name, file_bytes):
    """Generic CSV ingestion to Neo4j."""
    try:
        csv_str = file_bytes.decode("utf-8", errors="ignore")
        df = pd.read_csv(StringIO(csv_str))
        if df.empty:
            logging.warning("CSV file is empty, skipping Neo4j ingestion.")
            return

        df = df.astype(str).fillna("")
        with driver.session() as session:
            for _, row in df.iterrows():
                # Nodes for each column
                for col, val in row.items():
                    if val.strip() == "":
                        continue
                    session.run(
                        "MERGE (n:Node {label:$col, value:$val, file:$file})",
                        col=col, val=val, file=file_name
                    )
                # Relationships between columns in the same row
                columns = list(df.columns)
                for i in range(len(columns)):
                    for j in range(i+1, len(columns)):
                        val_i = row[columns[i]].strip()
                        val_j = row[columns[j]].strip()
                        if val_i and val_j:
                            session.run(
                                """
                                MATCH (a:Node {label:$col_i, value:$val_i, file:$file})
                                MATCH (b:Node {label:$col_j, value:$val_j, file:$file})
                                MERGE (a)-[:RELATED_TO]->(b)
                                """,
                                col_i=columns[i], val_i=val_i,
                                col_j=columns[j], val_j=val_j,
                                file=file_name
                            )
        logging.info(f"Ingested {len(df)} rows into Neo4j from {file_name}")
    except Exception as e:
        logging.error(f"Neo4j ingestion error: {e}")
        st.warning(f"Neo4j ingestion failed: {e}")

def ingest_kpi_parameter_csv(file_name, file_bytes):
    """Ingest KPI-Parameter CSV with impact info."""
    try:
        csv_str = file_bytes.decode("utf-8", errors="ignore")
        df = pd.read_csv(StringIO(csv_str))
        if df.empty:
            logging.warning("CSV is empty, skipping ingestion.")
            return

        df = df.astype(str).fillna("")
        with driver.session() as session:
            for _, row in df.iterrows():
                param = row.get("Parameter", "").strip()
                kpi = row.get("KPI", "").strip()
                impact = row.get("ImpactDirection", "").strip()

                if not param or not kpi:
                    continue

                session.run("MERGE (p:Parameter {name:$param})", param=param)
                session.run("MERGE (k:KPI {name:$kpi})", kpi=kpi)
                session.run(
                    """
                    MATCH (p:Parameter {name:$param})
                    MATCH (k:KPI {name:$kpi})
                    MERGE (p)-[r:AFFECTS]->(k)
                    SET r.impact = $impact, r.source_file = $file
                    """,
                    param=param, kpi=kpi, impact=impact, file=file_name
                )
        logging.info(f"Ingested {len(df)} KPI-Parameter mappings from {file_name}")
    except Exception as e:
        logging.error(f"Neo4j KPI ingestion error: {e}")
        st.warning(f"KPI-Parameter ingestion failed: {e}")

# ---------------- File Upload ----------------
# ---------------- File Upload ----------------
uploaded_file = st.file_uploader(
    "Upload a file (.txt, .pdf, .csv) to add to knowledge base",
    type=["txt", "pdf", "csv"]
)

if uploaded_file:
    file_name = uploaded_file.name
    logging.info(f"Uploaded file: {file_name}")
    file_texts = []

    try:
        # ---------------- TXT ----------------
        if file_name.lower().endswith(".txt"):
            file_texts = [uploaded_file.read().decode("utf-8", errors="ignore")]

        # ---------------- PDF ----------------
        elif file_name.lower().endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            file_texts = [page.extract_text() for page in pdf_reader.pages if page.extract_text()]

        # ---------------- CSV ----------------
        elif file_name.lower().endswith(".csv"):
            uploaded_file.seek(0)
            # Decode bytes manually with fallback
            try:
                content = uploaded_file.read().decode("utf-8")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                content = uploaded_file.read().decode("ISO-8859-1")

            df = pd.read_csv(StringIO(content))

            if not df.empty:
                # Create descriptive text per row
                for _, row in df.iterrows():
                    row_text = ", ".join([f"{col}: {val}" for col, val in row.items() if str(val).strip() != ""])
                    if row_text:
                        file_texts.append(row_text)

                # Decide ingestion type
                if set(["Parameter", "KPI", "ImpactDirection"]).issubset(df.columns):
                    ingest_kpi_parameter_csv(file_name, content.encode())
                else:
                    ingest_to_neo4j(file_name, content.encode())

        # ---------------- Chunk and Embed ----------------
        if file_texts:
            file_chunks = chunk_texts(file_texts, chunk_size=50)
            logging.info(f"Text chunked into {len(file_chunks)} chunks")

            embeddings_list = []
            for idx, chunk in enumerate(file_chunks, start=1):
                try:
                    resp = requests.post(
                        "http://localhost:8000/embed",
                        json={"texts": [chunk]},
                        timeout=60
                    )
                    resp.raise_for_status()
                    embedding = np.array(resp.json()["embeddings"], dtype="float32")
                    embeddings_list.append(embedding)
                except Exception as e:
                    logging.error(f"Error generating embedding for chunk {idx}: {e}")

            if embeddings_list:
                embeddings = np.vstack(embeddings_list)
                # Recreate FAISS index if dimension mismatch
                if faiss_mgr.index is not None and faiss_mgr.index.ntotal > 0:
                    if faiss_mgr.index.d != embeddings.shape[1]:
                        dim = embeddings.shape[1]
                        faiss_mgr.index = faiss.IndexFlatL2(dim)
                        faiss_mgr.ids = []

                faiss_mgr.add_vectors(embeddings, [file_name]*len(embeddings))
                st.success(f"Embeddings added to FAISS index for '{file_name}'")
        else:
            st.warning("No text extracted from the uploaded file.")

    except Exception as e:
        logging.error(f"Error processing file: {e}")
        st.error(f"Error processing file: {e}")

# ---------------- Neo4j KG Context ----------------
def get_neo4j_context(query_value, label="Parameter"):
    context_lines = []
    try:
        with driver.session() as session:
            cypher_query = f"""
            MATCH (n:{label} {{name:$val}})-[r:AFFECTS]-(k:KPI)
            RETURN n.name AS Parameter, k.name AS KPI, r.impact AS Impact
            LIMIT 50
            """
            result = session.run(cypher_query, val=query_value)
            rows = [dict(record) for record in result]

        for row in rows:
            context_lines.append(f"Parameter '{row['Parameter']}' affects KPI '{row['KPI']}' with impact: {row['Impact']}")
        return "\n".join(context_lines) if context_lines else "(No relevant KG context found)"
    except Exception as e:
        logging.error(f"Error fetching Neo4j context: {e}")
        return "(Error retrieving KG context)"

# ---------------- Nim LLM Integration ----------------
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

def query_nim_llm(prompt):
    try:
        completion = client.chat.completions.create(
            model="nvidia/nvidia-nemotron-nano-9b-v2",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
            top_p=0.95,
            max_tokens=1024,
            stream=True
        )
        output_text = ""
        for chunk in completion:
            reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
            if reasoning:
                output_text += reasoning
            if chunk.choices[0].delta.content is not None:
                output_text += chunk.choices[0].delta.content
        return output_text.strip()
    except Exception as e:
        logging.error(f"NVIDIA NIM LLM API call failed: {e}")
        return "(LLM integration failed)"

# ---------------- Query Interface ----------------
query = st.text_input("🔎 Ask a question about your knowledge base:")

if query:
    with st.spinner("Generating answer..."):
        try:
            # FAISS retrieval
            result = answer_query(query)
            faiss_context = "\n".join(result.get("top_docs", [])) or "(No FAISS context found)"

            # Neo4j KG context
            neo4j_context = get_neo4j_context(query_value=query)

            # Combine context
            combined_context = f"Knowledge Graph Context:\n{neo4j_context}\n\nDocument Context:\n{faiss_context}\n\nQuestion: {query}"

            # Query LLM
            llm_answer = query_nim_llm(combined_context)

            st.markdown("### **Answer (Nim LLM):**")
            st.info(llm_answer)

            st.markdown("### Top FAISS Documents")
            for doc in result.get("top_docs", []):
                st.write(f"- {doc}")

            st.markdown("### Neo4j Related Nodes")
            for line in neo4j_context.split("\n"):
                st.write(f"- {line}")

        except Exception as e:
            logging.error(f"Error processing query: {e}")
            st.error(f"Error processing query: {e}")

# ---------------- Sidebar: Neo4j Explorer ----------------
st.sidebar.header("🔗 Neo4j Graph Explorer")
neo4j_label = st.sidebar.text_input("Node Label (optional)", value="")
neo4j_value = st.sidebar.text_input("Node Value to search", value="")

if st.sidebar.button("Search Graph"):
    if neo4j_value:
        try:
            with driver.session() as session:
                if neo4j_label.strip():
                    query = f"""
                    MATCH (n:{neo4j_label} {{value:$val}})-[r:RELATED_TO]-(m)
                    RETURN n.value AS Node, type(r) AS Relation, m.value AS Related
                    LIMIT 20
                    """
                else:
                    query = """
                    MATCH (n {value:$val})-[r:RELATED_TO]-(m)
                    RETURN n.value AS Node, type(r) AS Relation, m.value AS Related
                    LIMIT 20
                    """
                result = session.run(query, val=neo4j_value)
                rows = [dict(record) for record in result]

            if rows:
                st.sidebar.markdown("### 🔹 Related Nodes")
                for row in rows:
                    st.sidebar.write(f"{row['Node']} --[{row['Relation']}]--> {row['Related']}")
            else:
                st.sidebar.info("No related nodes found.")
        except Exception as e:
            logging.error(f"Neo4j query error: {e}")
            st.sidebar.error(f"Error querying Neo4j: {e}")

# ---------------- Graph Visualization ----------------
if st.sidebar.button("Visualize Graph") and neo4j_value:
    try:
        with driver.session() as session:
            if neo4j_label.strip():
                query = f"""
                MATCH (n:{neo4j_label} {{value:$val}})-[r]-(m)
                RETURN n.value AS Node, type(r) AS Relation, m.value AS Related
                LIMIT 50
                """
            else:
                query = """
                MATCH (n {value:$val})-[r]-(m)
                RETURN n.value AS Node, type(r) AS Relation, m.value AS Related
                LIMIT 50
                """
            result = session.run(query, val=neo4j_value)
            rows = [dict(record) for record in result]

        if rows:
            net = Network(height="600px", width="100%", notebook=False)
            nodes_added = set()
            for row in rows:
                for node in [row['Node'], row['Related']]:
                    if node not in nodes_added:
                        net.add_node(node, label=node, color="lightblue" if node==row['Node'] else "lightgreen")
                        nodes_added.add(node)
                net.add_edge(row['Node'], row['Related'], label=row['Relation'])
            net.save_graph("graph.html")
            HtmlFile = open("graph.html", 'r', encoding='utf-8')
            components.html(HtmlFile.read(), height=600)
        else:
            st.sidebar.info("No nodes to visualize.")
    except Exception as e:
        logging.error(f"Neo4j graph visualization error: {e}")
        st.sidebar.error(f"Error visualizing graph: {e}")

# ---------------- Show FAISS Index ----------------
if st.sidebar.button("Show FAISS Index Documents"):
    st.sidebar.write(faiss_mgr.get_all_ids())
