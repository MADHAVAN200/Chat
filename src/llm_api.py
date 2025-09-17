# src/llm_api.py

from langchain.llms import Ollama

class LLMApi:
    def __init__(self, model_name="gemma3:1b"):
        """
        Initialize Ollama LLM client for local model.

        Args:
            model_name (str): Name of the locally installed Ollama model.
        """
        self.llm = Ollama(model=model_name)

    def generate_summary(self, context_text: str, question: str) -> str:
        """
        Generate a summary or answer from LLM given context and query.

        Args:
            context_text (str): Context text retrieved from documents.
            question (str): User query or question.

        Returns:
            str: Generated summary or answer.
        """
        prompt = (
            f"Question: {question}\n"
            f"Context:\n{context_text}\n"
            "Provide a concise summary answer based only on the context."
        )
        return self.llm(prompt)


# Example standalone usage
if __name__ == "__main__":
    example_context = (
        "Convolutional Neural Networks (CNNs) are deep learning models that excel "
        "in image classification by learning hierarchical features."
    )
    example_question = "Explain CNNs in simple terms."

    llm_api = LLMApi()
    summary = llm_api.generate_summary(example_context, example_question)
    print("Generated Summary:\n", summary)
