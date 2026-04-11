# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import os
import fitz  
import sqlite3
import chromadb
import logging
from uuid import uuid4
from typing import Dict, Any, Optional, List

from chromadb.utils import embedding_functions
from openenv.core.env_server.interfaces import Environment

try:
    from ..models import HiringAction, HiringObservation, HiringState
except ImportError:
    from models import HiringAction, HiringObservation, HiringState


os.environ["TOKENIZERS_PARALLELISM"] = "false"
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

class HiringEnvironment(Environment):

    SUPPORTS_CONCURRENT_SESSIONS: bool = False

    def __init__(self):
        """Initialize the hiring_env environment."""
        self._state = HiringState(episode_id=str(uuid4()), step_count=0)
        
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
        
        self._update_state_counts()
        self._reset_count = 0
        
        
    def _update_state_counts(self):
        self._state.indexed_count = self.collection.count()
        
                        
    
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
                ids=[file_id] 
            )
            
            self._update_state_counts()

            print(f"Successfully ingested: {candidate_name} ({file_id})")
            return True

        except Exception as e:
            print(f" Error during ingestion of {file_id}: {str(e)}")
        
            if os.path.exists(file_path):
                os.remove(file_path)
            raise e

    def reset(self) -> HiringObservation:

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM candidates")
            
        all_data = self.collection.get()
        if all_data['ids']:
            self.collection.delete(ids=all_data['ids'])
            
        for filename in os.listdir(self.upload_dir):
            os.remove(os.path.join(self.upload_dir, filename))
            
        self._state = HiringState()
        self._update_state_counts()

        self._state = HiringState(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1

        return HiringObservation(
            message="HARD RESET COMPLETE: All database records, vectors deleted and Outbox cleared.", 
            search_results=[]
        )

    def step(self, action: HiringAction) -> HiringObservation:  
        self._state.step_count += 1
        
        msg = "Action complete."
        current_reward = 0.0
        search_results = []
        
        if action.tool_name == "search_resumes":
            query = action.arguments.get("query", "")
            results = self.collection.query(query_texts=[query], n_results=5)
            ids, docs, metas = results.get('ids'), results.get('documents'), results.get('metadatas')
            if ids and ids[0] and docs and docs[0]:
                for i in range(len(ids[0])):
                    search_results.append({
                        "id": ids[0][i],
                        "metadata": metas[0][i] if metas else {},
                        "preview": str(docs[0][i])[:200] + "..." 
                    })
            msg = f"Found {len(search_results)} matches."
            current_reward = 0.1 if search_results else 0.0 

        return HiringObservation(
            message=msg, 
            search_results=search_results,
            reward=current_reward
        )

    @property
    def state(self) -> Any:
        return self._state
