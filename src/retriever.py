from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from src.corpus import Chunk

class Retriever:
    def __init__(self, ngram_range: Tuple[int, int] = (1, 1)):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            sublinear_tf=True,
            ngram_range=ngram_range
        )
        self.chunks: List[Chunk] = []
        self.tfidf_matrix = None

    def fit(self, chunks: List[Chunk]):
        """Fits the TF-IDF vectorizer on the provided chunks."""
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Chunk, float]]:
        """Retrieves the top-k chunks most similar to the query."""
        if self.tfidf_matrix is None:
            return []
            
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Get indices of top_k similarities
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            results.append((self.chunks[idx], score))
            
        return results
