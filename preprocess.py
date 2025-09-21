# preprocess.py
import spacy
import json
from collections import Counter
import re
import os

nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_entities(text):
    doc = nlp(text)
    ents = [ent.text for ent in doc.ents if len(ent.text) > 2]
    # fallback: noun chunks to find technical phrases
    if not ents:
        doc2 = nlp(text, disable=["ner"])
        ents = [chunk.text for chunk in doc2.noun_chunks if len(chunk.text.split()) <= 4]
    # standardize
    ents = [clean_text(e) for e in ents]
    return ents

def build_concepts_for_papers(input_jsonl="papers.jsonl", output_jsonl="papers_with_concepts.jsonl"):
    import pandas as pd
    df = pd.read_json(input_jsonl, lines=True)
    out = []
    for _, row in df.iterrows():
        text = (row["title"] + ". " + row["summary"])
        concepts = extract_entities(text)
        # add some heuristics: frequent nouns / tech tokens
        out.append({
            "id": row["id"],
            "title": row["title"],
            "summary": row["summary"],
            "published": row["published"],
            "authors": row["authors"],
            "concepts": list(dict.fromkeys(concepts))  # unique preserve order
        })
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for item in out:
            f.write(json.dumps(item) + "\n")
    print(f"Wrote {output_jsonl}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input", default="papers.jsonl")
    parser.add_argument("--out", dest="output", default="papers_with_concepts.jsonl")
    args = parser.parse_args()
    build_concepts_for_papers(args.input, args.output)
