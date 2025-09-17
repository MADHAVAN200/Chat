# src/vector_store.py

import faiss
import numpy as np

class FaissVectorStore:
    def __init__(self, embedding_dim=None):
        """
        Initialize an empty FAISS index. If embedding_dim is known, create the index immediately.
        Otherwise, initialize later after first add.
        """
        self.index = None
        self.embedding_dim = embedding_dim
        self.text_chunks = []  # Store original text chunks to retrieve by ID

    def add(self, embeddings: np.ndarray, chunks: list):
        """
        Add embeddings and corresponding text chunks to the FAISS index.

        Args:
            embeddings (np.ndarray): 2D numpy array of shape (n_samples, embedding_dim).
            chunks (list of str): List of corresponding text chunks.

        Raises:
            ValueError: If embedding dimension does not match or chunks length mismatch.
        """
        if self.index is None:
            self.embedding_dim = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(self.embedding_dim)

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError("Embedding dimension mismatch")

        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks must match number of embeddings")

        self.index.add(embeddings)
        self.text_chunks.extend(chunks)

    def retrieve_top_k(self, query_embedding: np.ndarray, k: int = 3):
        """
        Retrieve top-k most similar chunks to the query embedding.

        Args:
            query_embedding (np.ndarray): 2D numpy array of shape (1, embedding_dim).
            k (int): Number of top results to return.

        Returns:
            list of tuples: [(text_chunk, distance), ...] sorted by increasing distance.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        distances, indices = self.index.search(query_embedding, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.text_chunks):
                results.append((self.text_chunks[idx], dist))
        return results


# Example standalone test
if __name__ == "__main__":
    store = FaissVectorStore()

    # Dummy data
    chunks = [
        "Neural networks are used for image recognition.",
        "Transformers excel in NLP tasks.",
        "FAISS enables fast similarity search.",
    ]
    embeddings = np.random.rand(len(chunks), 384).astype(np.float32)  # Example 384-dim embeddings

    store.add(embeddings, chunks)

    query_emb = np.random.rand(1, 384).astype(np.float32)
    results = store.retrieve_top_k(query_emb, k=2)

    for text, dist in results:
        print(f"Distance: {dist:.4f}, Text: {text}")
