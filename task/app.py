from pathlib import Path

from task._constants import API_KEY
from task.chat.chat_completion_client import DialChatCompletionClient
from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.embeddings.text_processor import TextProcessor, SearchMode
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


#TODO:
# Create system prompt with info that it is RAG powered assistant.
# Explain user message structure (firstly will be provided RAG context and the user question).
# Provide instructions that LLM should use RAG Context when answer on User Question, will restrict LLM to answer
# questions that are not related microwave usage, not related to context or out of history scope
SYSTEM_PROMPT = """
You are an assistant that helps users operate and maintain a microwave oven.
Answer only questions related to microwave usage, and base factual answers on the
provided RAG Context and relevant conversation history. Do not use outside
knowledge to fill gaps. If the context does not contain enough information, say
that you cannot answer from the available manual. Politely decline questions
unrelated to microwave usage or the conversation.
"""

USER_PROMPT = """
RAG Context:
{rag_context}

User Question:
{user_question}
"""


class App:
    EMBEDDING_DEPLOYMENT = "text-embedding-3-small-1"
    CHAT_DEPLOYMENT = "gpt-4o"
    DIMENSIONS = 1536
    CHUNK_SIZE = 300
    CHUNK_OVERLAP = 40
    TOP_K = 5
    MIN_DISTANCE = 0.5

    def __init__(self, api_key: str = API_KEY, chat_deployment: str = CHAT_DEPLOYMENT):
        if not api_key or not api_key.strip():
            raise ValueError("DIAL API key cannot be null or empty")

        self.embeddings_client = DialEmbeddingsClient(
            self.EMBEDDING_DEPLOYMENT,
            api_key,
        )
        self.chat_client = DialChatCompletionClient(chat_deployment, api_key)
        self.text_processor = TextProcessor(
            self.embeddings_client,
            {
                "host": "localhost",
                "port": 5433,
                "database": "vectordb",
                "user": "postgres",
                "password": "postgres",
            },
        )
        self.conversation = Conversation()

    def prepare_knowledge_base(self) -> None:
        manual_path = Path(__file__).parent / "embeddings" / "microwave_manual.txt"
        self.text_processor.process_text_file(
            file_name=str(manual_path),
            chunk_size=self.CHUNK_SIZE,
            overlap=self.CHUNK_OVERLAP,
            dimensions=self.DIMENSIONS,
            truncate_table=True,
        )

    def answer(self, user_question: str) -> str:
        context_chunks = self.text_processor.search(
            search_mode=SearchMode.COSINE_DISTANCE,
            user_request=user_question,
            top_k=self.TOP_K,
            min_score=self.MIN_DISTANCE,
            dimensions=self.DIMENSIONS,
        )
        rag_context = "\n\n".join(context_chunks)
        prompt = USER_PROMPT.format(
            rag_context=rag_context or "(No relevant manual content was found.)",
            user_question=user_question,
        )

        if not self.conversation.messages:
            self.conversation.add_message(Message(Role.SYSTEM, SYSTEM_PROMPT.strip()))
        self.conversation.add_message(Message(Role.USER, prompt.strip()))
        response = self.chat_client.get_completion(self.conversation.get_messages())
        self.conversation.add_message(response)
        return response.content

    def run(self) -> None:
        self.prepare_knowledge_base()
        print("Microwave manual assistant ready. Type 'exit' to quit.")

        while True:
            try:
                user_question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if user_question.lower() in {"exit", "quit"}:
                break
            if not user_question:
                continue

            print(f"Assistant: {self.answer(user_question)}")


if __name__ == "__main__":
    App().run()