from enum import StrEnum

import psycopg2
from psycopg2.extras import RealDictCursor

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

    #TODO:
    # provide method `process_text_file` that will:
    #   - apply file name, chunk size, overlap, dimensions and bool of the table should be truncated
    #   - truncate table with vectors if needed
    #   - load content from file and generate chunks (in `utils.text` present `chunk_text` that will help do that)
    #   - generate embeddings from chunks
    #   - save (insert) embeddings and chunks to DB
    #       hint 1: embeddings should be saved as string list
    #       hint 2: embeddings string list should be casted to vector ({embeddings}::vector)
    def process_text_file(self, file_name: str, chunk_size: int, overlap: int, dimensions: int, truncate_table: bool):
        """Process text file and store embeddings in DB"""
        if truncate_table:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("TRUNCATE TABLE vectors")
                    conn.commit()

        with open(file_name, 'r', encoding='utf-8') as f:
            text = f.read()

        chunks = chunk_text(text, chunk_size, overlap)
        embeddings = [self.embeddings_client.get_embedding(chunk, dimensions) for chunk in chunks]

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                for chunk, embedding in zip(chunks, embeddings):
                    cur.execute(
                        "INSERT INTO vectors (text, embedding) VALUES (%s, %s::vector)",
                        (chunk, str(embedding))
                    )
                conn.commit()




    #TODO:
    # provide method `search` that will:
    #   - apply search mode, user request, top k for search, min score threshold and dimensions
    #   - generate embeddings from user request
    #   - search in DB relevant context
    #     hint 1: to search it in DB you need to create just regular select query
    #     hint 2: Euclidean distance `<->`, Cosine distance `<=>`
    #     hint 3: You need to extract `text` from `vectors` table
    #     hint 4: You need to filter distance in WHERE clause
    #     hint 5: To get top k use `limit`
    def search(self, search_mode: str, user_request: str, top_k: int, min_score: float, dimensions: int):
        """Search for relevant context in DB based on user request"""
        query_embedding = self.embeddings_client.get_embedding(user_request, dimensions)

        distance_operator = "<->" if search_mode == TextProcessor.EUCLIDIAN_DISTANCE else "<=>"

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
                    (query_embedding, min_score, query_embedding, top_k)
                )
                results = cur.fetchall()
        return [row[0] for row in results]

