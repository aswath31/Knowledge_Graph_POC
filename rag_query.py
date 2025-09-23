import numpy as np
import logging
from faiss_manager import FAISSManager
from embeddings import get_embeddings, generate_answer
from neo4j import GraphDatabase

# ---------------- Setup Logging ----------------
logging.basicConfig(
    filename="app.log",
    filemode="a",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

logging.info("RAG module initialized")

# ---------------- Neo4j Setup ----------------
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "test1234"  # set your password
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
logging.info("Connected to Neo4j")

# ---------------- Global FAISSManager Instance ----------------
faiss_mgr: FAISSManager = None

def set_faiss_index(manager: FAISSManager, ids: list):
    global faiss_mgr
    faiss_mgr = manager
    faiss_mgr.ids = ids
    logging.info(f"FAISS index set with {len(ids)} documents")

def search_faiss(query, k=5):
    try:
        embeddings = get_embeddings(query)
        v = np.array(embeddings).astype("float32")
        if faiss_mgr:
            doc_ids = faiss_mgr.search(v, k)
            logging.info(f"FAISS search for query '{query}' returned {len(doc_ids)} documents")
            return doc_ids
        else:
            logging.warning("FAISS manager is not initialized")
            return []
    except Exception as e:
        logging.error(f"Error in FAISS search for query '{query}': {str(e)}")
        return []

def query_neo4j(concepts):
    related = []
    try:
        with driver.session() as session:
            for c in concepts:
                result = session.run("""
                    MATCH (e:Entity {name:$c})--(n) RETURN DISTINCT n.name LIMIT 5
                """, c=c)
                concept_related = [r["n.name"] for r in result]
                logging.info(f"Neo4j query for concept '{c}' returned {len(concept_related)} related entities")
                related += concept_related
        return list(set(related))
    except Exception as e:
        logging.error(f"Error querying Neo4j for concepts {concepts}: {str(e)}")
        return []

def answer_query(query, k=5):
    try:
        logging.info(f"Processing query: {query}")
        doc_ids = search_faiss(query, k)
        concepts = [w for w in query.split() if len(w) > 3]
        related = query_neo4j(concepts)
        context = f"Docs: {doc_ids}\nRelated: {related}"
        answer = generate_answer(query, context)
        logging.info(f"Generated answer for query '{query}'")
        return {"answer": answer, "top_docs": doc_ids, "concepts": concepts, "related_docs": related}
    except Exception as e:
        logging.error(f"Error generating answer for query '{query}': {str(e)}")
        return {"answer": "", "top_docs": [], "concepts": [], "related_docs": []}
