# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.


from uuid import uuid4
import os
import fitz  
import sqlite3
import chromadb
from chromadb.utils import embedding_functions

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import HiringAction, HiringObservation
except ImportError:
    from models import HiringAction, HiringObservation


class HiringEnvironment(Environment):

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        """Initialize the hiring_env environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(current_dir, "data")
        self.upload_dir = os.path.join(self.data_dir, "resumes")
        self.db_path = os.path.join(self.data_dir, "hiring.db")
        self.chroma_path = os.path.join(self.data_dir, "chroma_db")
        
        
        os.makedirs(self.upload_dir, exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    file_path TEXT,
                    file_id TEXT
                )
            """)
        
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.chroma_client = chromadb.PersistentClient(path=self.chroma_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="resume_vectors",
            embedding_function=self.embedding_fn # type: ignore
        )
        
        self._reset_count = 0
        
    def ingest_pdf(self, file_id: str, candidate_name: str):

        file_path = os.path.join(self.upload_dir, file_id)
    
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_id} not found in staging area.")

        try:   
            doc = fitz.open(file_path)
            pages_text = []
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_text = str(page.get_text())
                text = page_text.strip()
                if text:
                    pages_text.append(text)
        
            full_text = "\n\n".join(pages_text)
        
            if not full_text.strip():
                full_text = "Empty or non-parsable PDF content."

            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO candidates (name, file_path, file_id) VALUES (?, ?, ?)",
                    (candidate_name, file_path, file_id)
                )

            self.collection.add(
                documents=[full_text],
                metadatas=[{
                    "candidate_name": candidate_name, 
                    "file_id": file_id,
                    "type": "resume"
                }],
                ids=[file_id] # Using file_id as the unique key in Chroma
            )

            print(f"Successfully ingested: {candidate_name} ({file_id})")
            return True

        except Exception as e:
            print(f" Error during ingestion of {file_id}: {str(e)}")
        
            if os.path.exists(file_path):
                os.remove(file_path)
            raise e

    def reset(self) -> HiringObservation:
        """
        Reset the environment.

        Returns:
            HiringObservation with a ready message
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1

        return HiringObservation(
            echoed_message="Hiring Env environment ready!",
            message_length=0,
            done=False,
            reward=0.0,
        )

    def step(self, action: HiringAction) -> HiringObservation:  # type: ignore[override]
        """
        Execute a step in the environment by echoing the message.

        Args:
            action: HiringAction containing the message to echo

        Returns:
            HiringObservation with the echoed message and its length
        """
        self._state.step_count += 1

        message = action.message
        length = len(message)

        # Simple reward: longer messages get higher rewards
        reward = length * 0.1

        return HiringObservation(
            echoed_message=message,
            message_length=length,
            done=False,
            reward=reward,
            metadata={"original_message": message, "step": self._state.step_count},
        )

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
