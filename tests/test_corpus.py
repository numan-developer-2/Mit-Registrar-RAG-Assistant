import pytest
import pandas as pd
import os
from src.corpus import chunk_text, Chunk

def test_chunk_text_counts_and_overlap():
    text = "one two three four five six seven eight nine ten"
    source_id = "TEST-01"
    
    # Case 1: No overlap
    # size 5, overlap 0 -> 2 chunks
    chunks = chunk_text(text, source_id, chunk_size=5, overlap=0)
    assert len(chunks) == 2
    assert chunks[0].text == "one two three four five"
    assert chunks[1].text == "six seven eight nine ten"
    
    # Case 2: With overlap
    # size 5, overlap 2
    # Chunk 1: indices 0-5 -> "one two three four five"
    # start = 5 - 2 = 3
    # Chunk 2: indices 3-8 -> "four five six seven eight"
    # start = 8 - 2 = 6
    # Chunk 3: indices 6-11 -> "seven eight nine ten"
    chunks = chunk_text(text, source_id, chunk_size=5, overlap=2)
    assert len(chunks) == 3
    assert chunks[0].text == "one two three four five"
    assert chunks[1].text == "four five six seven eight"
    assert chunks[2].text == "seven eight nine ten"

def test_csv_loading():
    questions_path = "data/questions.csv"
    manifest_path = "data/source_manifest.csv"
    
    assert os.path.exists(questions_path)
    assert os.path.exists(manifest_path)
    
    df_q = pd.read_csv(questions_path)
    df_m = pd.read_csv(manifest_path)
    
    # 20 questions
    assert len(df_q) == 20
    
    # Required columns
    expected_q_cols = {"id", "question", "split", "type", "expected_source_ids"}
    assert expected_q_cols.issubset(set(df_q.columns))
    
    expected_m_cols = {"source_id", "url"}
    assert expected_m_cols.issubset(set(df_m.columns))
    
    # Source IDs in questions should exist in manifest
    manifest_sources = set(df_m["source_id"])
    for _, row in df_q.iterrows():
        if pd.isna(row["expected_source_ids"]):
            continue
        sources = [s.strip() for s in str(row["expected_source_ids"]).split(",")]
        for s in sources:
            if s and s != "None":
                assert s in manifest_sources, f"Source {s} from question {row['id']} not in manifest"
