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
        
        # --- CHROMADB INIT LOGIC ---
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
        # --- RESUME PARSING LOGIC ---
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
            print(f"Successfully ingested: {candidate_name} ({file_id})")
            return True

        except Exception as e:
            print(f" Error during ingestion of {file_id}: {str(e)}")
            if os.path.exists(file_path):
                os.remove(file_path)
            raise e

    def reset(self) -> HiringObservation:
        """
        CHANGE 1: Reset now initializes your mock Email and Calendar state 
        instead of just returning an echo message.
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1
        
        # Initialize Mock Email State for the Hackathon Grader
        self.inbox = [
            {
                "id": "email_001",
                "sender": "candidate.a@example.com",
                "subject": "Interview Confirmation Request",
                "body": "Hi there, could you please confirm what time my technical interview is tomorrow? Thanks, Candidate A."
            }
        ]
        self.sent_emails = []
        
       # ---> UPDATE THIS: Write the mock calendar state to the Database <---
        with sqlite3.connect(self.db_path) as conn:
            # 1. Clear out any old events from previous runs
            conn.execute("DELETE FROM calendar_events")
            
            # 2. Insert the specific mock event needed for the grader
            conn.execute("""
                INSERT INTO calendar_events (id, date_str, time_str, duration_mins, title)
                VALUES (?, ?, ?, ?, ?)
            """, ("evt_1", "2026-04-12", "10:00", 45, "Technical Interview - Candidate A"))
        

        return HiringObservation(
            system_message="Environment initialized. Read your inbox to begin.",
            inbox_summary=[{"id": e["id"], "sender": e["sender"], "subject": e["subject"]} for e in self.inbox],
            done=False,
            reward=0.0
        )

    def step(self, action: HiringAction) -> HiringObservation:  # type: ignore[override]
        """
        CHANGE 2: The Action Router. This handles the LLM's JSON actions 
        and applies the strict 0.0 or 1.0 hackathon grading logic.
        """
        self._state.step_count += 1
        
        obs = HiringObservation(
            system_message="Action processed.",
            inbox_summary=[{"id": e["id"], "sender": e["sender"], "subject": e["subject"]} for e in self.inbox],
            done=False,
            reward=0  # Default to 0 to enforce strict hackathon rules
        )
        
        try:
            if action.action_type == "read_email":
                email = next((e for e in self.inbox if e["id"] == action.target_id), None)
                if email:
                    obs.current_email_content = email["body"]
                    obs.system_message = f"Read email {action.target_id} successfully. Content: {email['body']}"
                else:
                    obs.system_message = f"Error: Email {action.target_id} not found."
            
            elif action.action_type == "send_email":
                new_email = {
                    "id": f"email_sent_{uuid4().hex[:6]}",
                    "recipient": action.recipient,
                    "subject": action.subject,
                    "body": action.body
                }
                self.sent_emails.append(new_email)
                obs.system_message = f"Email sent successfully to {action.recipient}."
                
                # --- GRADING LOGIC (EASY TASK) ---
                # To get a 1, the LLM must email candidate.a and include the time "10:00"
                if action.recipient == "candidate.a@example.com" and "10:00" in action.body:
                    obs.reward = 1  # Success!
                    obs.done = True   # End the episode
                    obs.system_message += " Task complete. Perfect response."
                else:
                    obs.reward = 0  # Failed attempt, keep trying
            
            elif action.action_type == "check_calendar":
                events = self.calendar.get(action.date_str, [])
                obs.calendar_events = events
                obs.system_message = f"Retrieved {len(events)} events for {action.date_str}. Events: {events}"
                
            elif action.action_type == "schedule_interview":
                if action.date_str not in self.calendar:
                    self.calendar[action.date_str] = []
                
                new_event = {
                    "id": f"evt_{uuid4().hex[:6]}",
                    "time": action.time_str,
                    "duration": action.duration_mins,
                    "title": action.subject or "Scheduled Interview"
                }
                self.calendar[action.date_str].append(new_event)
                obs.system_message = f"Scheduled interview on {action.date_str} at {action.time_str}."
                
            else:
                obs.system_message = f"Action '{action.action_type}' executed."
                
        except Exception as e:
            obs.system_message = f"Error executing action: {str(e)}"
            
        obs.metadata = {"step": self._state.step_count}
        return obs

    @property
    def state(self) -> State:
        return self._state