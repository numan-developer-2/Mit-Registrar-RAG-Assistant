import os
import re
from typing import List, Dict
from dataclasses import dataclass

@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    text: str

def load_corpus(corpus_dir: str) -> List[Dict]:
    """Loads all markdown files from the corpus directory."""
    corpus = []
    for filename in os.listdir(corpus_dir):
        if filename.endswith(".md"):
            source_id = filename.replace(".md", "")
            path = os.path.join(corpus_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
                # Split header and body. Header ends after "MIT text" line or after two newlines.
                parts = re.split(r"Note: Unofficial own summary, not MIT text\n\n", content)
                if len(parts) > 1:
                    body = parts[1].strip()
                else:
                    # Fallback: find the first double newline
                    body = content.split("\n\n", 1)[-1].strip()
                
                corpus.append({"source_id": source_id, "text": body})
    return corpus

def chunk_text(text: str, source_id: str, chunk_size: int, overlap: int) -> List[Chunk]:
    """Chunks text by words with overlap."""
    words = text.split()
    chunks = []
    
    if not words:
        return []

    start = 0
    chunk_idx = 1
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        
        chunks.append(Chunk(
            chunk_id=f"{source_id}#c{chunk_idx}",
            source_id=source_id,
            text=chunk_text
        ))
        
        if end >= len(words):
            break
            
        start += (chunk_size - overlap)
        chunk_idx += 1
        
    return chunks

def get_all_chunks(corpus_dir: str, chunk_size: int, overlap: int) -> List[Chunk]:
    """Loads corpus and returns all chunks."""
    corpus = load_corpus(corpus_dir)
    all_chunks = []
    for item in corpus:
        all_chunks.extend(chunk_text(item["text"], item["source_id"], chunk_size, overlap))
    return all_chunks
