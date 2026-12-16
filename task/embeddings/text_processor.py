from enum import StrEnum
from pathlib import Path

import psycopg2

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def process_text_file(self, file_name: str, chunk_size: int, overlap: int, dimensions: int, truncate_table: bool):
        """Process text file and store embeddings in DB"""
        path = Path(file_name)
        text = path.read_text(encoding="utf-8")
        chunks = chunk_text(text, chunk_size, overlap)
        embeddings = self.embeddings_client.get_embeddings(chunks, dimensions) if chunks else {}

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                if truncate_table:
                    cur.execute("TRUNCATE TABLE vectors")
                for index, chunk in enumerate(chunks):
                    embedding = embeddings[index]
                    cur.execute(
                        """
                        INSERT INTO vectors (document_name, text, embedding)
                        VALUES (%s, %s, %s::vector)
                        """,
                        (path.name, chunk, str(embedding)),
                    )

    def search(self, search_mode: str, user_request: str, top_k: int, min_score: float, dimensions: int):
        """Search for relevant context in DB based on user request"""
        mode = SearchMode(search_mode)
        distance_operator = "<->" if mode == SearchMode.EUCLIDIAN_DISTANCE else "<=>"
        query_embedding = self.embeddings_client.get_embeddings([user_request], dimensions)[0]
        embedding_value = str(query_embedding)

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT text
                    FROM vectors
                    WHERE embedding {distance_operator} %s <= %s
                    ORDER BY embedding {distance_operator} %s
                    LIMIT %s
                    """,
                    (embedding_value, min_score, embedding_value, top_k)
                )
                results = cur.fetchall()
        return [row[0] for row in results]

