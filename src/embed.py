# src/embed.py

from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize the embedding model.
        
        Args:
            model_name (str): Huggingface model name to load.
        """
        self.model = SentenceTransformer(model_name)

    def embed_text(self, texts, convert_to_numpy: bool = True):
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts (List[str]): List of strings to embed.
            convert_to_numpy (bool): Return numpy array if True, else tensor.
        
        Returns:
            np.ndarray or torch.Tensor: Embeddings for the input texts.
        """
        embeddings = self.model.encode(texts, convert_to_tensor=not convert_to_numpy, show_progress_bar=True)
        if convert_to_numpy:
            embeddings = embeddings if isinstance(embeddings, np.ndarray) else embeddings.cpu().numpy()
        return embeddings

# Convenience function
def embed_text_chunks(chunks, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    """
    Embed a list of text chunks using the specified model.
    
    Args:
        chunks (List[str]): List of text chunks.
        model_name (str): Huggingface sentence-transformers model.
    
    Returns:
        np.ndarray: Embeddings as numpy array.
    """
    embedder = Embedder(model_name=model_name)
    return embedder.embed_text(chunks)

# Example usage:
if __name__ == "__main__":
    sample_texts = [
        "Convolutional Neural Networks are used for image processing tasks.",
        "Transformers have transformed NLP."
    ]
    embeddings = embed_text_chunks(sample_texts)
    print(f"Generated embeddings shape: {embeddings.shape}")
