# src/keywords.py

import re
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer, util

class KeywordExtractor:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Initialize keyword extraction model and embedding model.
        
        Args:
            model_name (str): Huggingface sentence-transformer model name for embeddings.
        """
        self.kw_model = KeyBERT()
        self.embed_model = SentenceTransformer(f"sentence-transformers/{model_name}")

    def clean_text(self, text: str) -> str:
        """
        Clean text by lowercasing and removing unwanted characters.
        
        Args:
            text (str): Input text.
        
        Returns:
            str: Cleaned text.
        """
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s]', '', text)
        return text.strip().lower()

    def extract_keywords(self, text: str, top_n: int = 20, keyphrase_ngram_range=(1,3)) -> list:
        """
        Extract keywords/keyphrases using KeyBERT.
        
        Args:
            text (str): Input text.
            top_n (int): Number of top keywords to return.
            keyphrase_ngram_range (tuple): Range of ngrams for keyphrases.
        
        Returns:
            list of str: List of extracted keywords.
        """
        cleaned_text = self.clean_text(text)
        keywords = self.kw_model.extract_keywords(
            cleaned_text, 
            keyphrase_ngram_range=keyphrase_ngram_range, 
            stop_words='english', 
            top_n=top_n
        )
        # Convert to lowercase keywords
        return [kw.lower() for kw, _ in keywords]

    def embed_keywords(self, keywords: list):
        """
        Get embeddings for the list of keywords.
        
        Args:
            keywords (list of str): Keywords to embed.
        
        Returns:
            torch.Tensor: Embeddings tensor.
        """
        return self.embed_model.encode(keywords, convert_to_tensor=True)

    def semantic_match(self, query_keywords: list, doc_keywords: list, threshold: float = 0.5):
        """
        Perform semantic similarity matching between query and document keywords.
        
        Args:
            query_keywords (list of str): Keywords from query.
            doc_keywords (list of str): Keywords from document.
            threshold (float): Similarity threshold for matches.
        
        Returns:
            list of tuples: (query_kw, doc_kw, similarity_score) for matches above threshold.
        """
        query_emb = self.embed_keywords(query_keywords)
        doc_emb = self.embed_keywords(doc_keywords)
        cosine_scores = util.cos_sim(query_emb, doc_emb)
        
        matches = []
        for i, q_kw in enumerate(query_keywords):
            for j, d_kw in enumerate(doc_keywords):
                score = cosine_scores[i][j].item()
                if score >= threshold:
                    matches.append((q_kw, d_kw, score))
        matches.sort(key=lambda x: x[2], reverse=True)
        return matches

# Example usage in standalone mode
if __name__ == "__main__":
    doc_text = """
    Convolutional Neural Networks are powerful deep learning models used for image processing.
    They automatically learn spatial features through layers.
    """

    query_text = "Explain convolutional networks used in computer vision."

    kw_extractor = KeywordExtractor()
    doc_keywords = kw_extractor.extract_keywords(doc_text)
    query_keywords = kw_extractor.extract_keywords(query_text)

    print("Document Keywords:", doc_keywords)
    print("Query Keywords:", query_keywords)

    matched = kw_extractor.semantic_match(query_keywords, doc_keywords, threshold=0.4)
    print("Matched Keywords and scores:")
    for q, d, score in matched:
        print(f"{q} <-> {d} | Score: {score:.3f}")
