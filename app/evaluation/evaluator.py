from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from app.src.config import GOOGLE_API_KEY, GEMINI_CHAT_MODEL

class RAGEvaluator:
    def __init__(self, mode: str = "rag"):
        """
        mode = "rag" → uses faithfulness + context metrics (slower, needs contexts)
        mode = "qa"  → only compares Q/A vs ground truth (faster, ignores contexts)
        """
        if not GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")

        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_CHAT_MODEL,
            google_api_key=GOOGLE_API_KEY
        )

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=GOOGLE_API_KEY
        )

        if mode == "rag":
            self.metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        elif mode == "qa":
            self.metrics = [answer_relevancy]  # fastest, only Q vs A
        else:
            raise ValueError("mode must be 'rag' or 'qa'")

    def evaluate_run(self, dataset):
        result = evaluate(
            dataset,
            metrics=self.metrics,
            llm=self.llm,
            embeddings=self.embeddings
        )
        return result
