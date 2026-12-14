import pytest
from src.corpus import Chunk
from src.retriever import Retriever

def test_retriever_top_1():
    chunks = [
        Chunk(chunk_id="C1", source_id="S1", text="The quick brown fox jumps over the lazy dog"),
        Chunk(chunk_id="C2", source_id="S2", text="Artificial intelligence is transforming the world"),
        Chunk(chunk_id="C3", source_id="S3", text="The capital of France is Paris")
    ]
    
    retriever = Retriever()
    retriever.fit(chunks)
    
    # Query related to C1
    results = retriever.retrieve("fox dog", top_k=1)
    assert len(results) == 1
    assert results[0][0].chunk_id == "C1"
    
    # Query related to C3
    results = retriever.retrieve("Paris France", top_k=1)
    assert len(results) == 1
    assert results[0][0].chunk_id == "C3"
