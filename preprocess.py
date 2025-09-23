# preprocess.py
import spacy
import json
from collections import Counter
import re
import os

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    """Clean extra spaces and normalize text."""
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_entities(text):
    """
    Extract named entities or noun chunks if no entities found.
    """
    doc = nlp(text)
    ents = [ent.text for ent in doc.ents if len(ent.text) > 2]
    # fallback: noun chunks to find technical phrases
    if not ents:
        doc2 = nlp(text, disable=["ner"])
        ents = [chunk.text for chunk in doc2.noun_chunks if len(chunk.text.split()) <= 4]
    ents = [clean_text(e) for e in ents]
    return ents

def extract_entities_and_relationships(text):
    """
    Extract entities and simple relationships (subject-verb-object triples).
    Returns: (entities, relationships)
    """
    doc = nlp(text)
    # Entities (unique)
    entities = list(set([ent.text for ent in doc.ents if len(ent.text) > 2]))
    if not entities:
        entities = extract_entities(text)

    relationships = []
    for token in doc:
        if token.dep_ == "ROOT":
            # subject(s)
            subj = [w.text for w in token.lefts if w.dep_ in ("nsubj", "nsubjpass")]
            # object(s)
            obj = [w.text for w in token.rights if w.dep_ in ("dobj", "pobj")]
            if subj and obj:
                relationships.append((subj[0], token.lemma_, obj[0]))

    return entities, relationships

def build_concepts_for_papers(input_jsonl="papers.jsonl", output_jsonl="papers_with_concepts.jsonl"):
    """
    Reads papers.jsonl and appends extracted concepts.
    """
    import pandas as pd
    df = pd.read_json(input_jsonl, lines=True)
    out = []
    for _, row in df.iterrows():
        text = (row["title"] + ". " + row["summary"])
        concepts = extract_entities(text)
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
