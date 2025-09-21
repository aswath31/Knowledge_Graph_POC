# fetch_arxiv.py
import requests
import xml.etree.ElementTree as ET
from time import sleep
from tqdm import tqdm
import pandas as pd

ARXIV_BASE = "http://export.arxiv.org/api/query"

def fetch_arxiv(query="cat:cs.CL", max_results=200):
    # query examples: "cat:cs.CL" (computational linguistics), "cat:cs.LG"
    results = []
    batch = 50
    for start in range(0, max_results, batch):
        params = {
            "search_query": query,
            "start": start,
            "max_results": min(batch, max_results - start),
            "sortBy": "submittedDate",
            "sortOrder": "descending"
        }
        resp = requests.get(ARXIV_BASE, params=params, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)
        for e in entries:
            id_ = e.find("atom:id", ns).text
            title = e.find("atom:title", ns).text.strip().replace("\n", " ")
            summary = e.find("atom:summary", ns).text.strip().replace("\n", " ")
            published = e.find("atom:published", ns).text
            authors = [a.find("atom:name", ns).text for a in e.findall("atom:author", ns)]
            results.append({
                "id": id_,
                "title": title,
                "summary": summary,
                "published": published,
                "authors": authors
            })
        sleep(0.5)
    return pd.DataFrame(results)

if __name__ == "__main__":
    df = fetch_arxiv(query="cat:cs.AI", max_results=200)
    df.to_json("papers.jsonl", orient="records", lines=True)
    print("Saved papers.jsonl")
