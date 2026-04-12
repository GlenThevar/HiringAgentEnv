# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import os
import sqlite3
import logging
from uuid import uuid4
import fitz  
import chromadb
from chromadb.utils import embedding_functions
from typing import Dict, Any, Optional, List

from openenv.core.env_server.interfaces import Environment

try:
    from ..models import HiringAction, HiringObservation, HiringState
except ImportError:
    from models import HiringAction, HiringObservation, HiringState

# --- TEAMMATE'S ENV SETUP ---
os.environ["TOKENIZERS_PARALLELISM"] = "false"
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)


class HiringEnvironment(Environment):
    # Teammate updated this to False
    SUPPORTS_CONCURRENT_SESSIONS: bool = False

    def __init__(self):
        """Initialize the hiring_env environment."""
        # Teammate updated State to HiringState
        self._state = HiringState(episode_id=str(uuid4()), step_count=0)
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(current_dir, "data")
        self.upload_dir = os.path.join(self.data_dir, "resumes")
        self.db_path = os.path.join(self.data_dir, "hiring.db")
        self.chroma_path = os.path.join(self.data_dir, "chroma_db")
        
        os.makedirs(self.upload_dir, exist_ok=True)
        
        # --- UNIFIED DATABASE SETUP ---
        with sqlite3.connect(self.db_path) as conn:
            # Teammate's resume table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    file_path TEXT,
                    file_id TEXT
                )
            """)
            # Your calendar table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS calendar_events (
                    id TEXT PRIMARY KEY,
                    date_str TEXT,
                    time_str TEXT,
                    duration_mins INTEGER,
                    title TEXT
                )
            """)
            # Your Shortlist Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shortlist (
                    id TEXT PRIMARY KEY,
                    candidate_id TEXT,
                    notes TEXT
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
        # --- TEAMMATE'S RESUME PARSING LOGIC ---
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
        """UNIFIED RESET: Clears both teammate's data and your calendar data."""
        
        # 1. Teammate's Hard Reset Logic (Resumes & Chroma)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM candidates")
            
        all_data = self.collection.get()
        if all_data['ids']:
            self.collection.delete(ids=all_data['ids'])
            
        for filename in os.listdir(self.upload_dir):
            os.remove(os.path.join(self.upload_dir, filename))
            
        self._state = HiringState(episode_id=str(uuid4()), step_count=0)
        self._update_state_counts()
        self._reset_count += 1
        
        # 2. Your Reset Logic (Mock Emails)
       # 2. Your Reset Logic (Mock Emails)
        self.inbox = [
            {
                "id": "email_001",
                "sender": "candidate.a@example.com",
                "subject": "Interview Confirmation Request",
                "body": "Hi there, I would like to schedule my technical interview for tomorrow at exactly 10:00 AM. Does that work for you? Thanks, Candidate A."
            }
        ]
        self.sent_emails = []
        
        # 3. Your Reset Logic (Mock Calendar via SQLite)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM calendar_events")
            
            # THE TRAP: We block 10:00 AM with a mandatory meeting
            conn.execute("""
                INSERT INTO calendar_events (id, date_str, time_str, duration_mins, title)
                VALUES (?, ?, ?, ?, ?)
            """, ("evt_conflict_1", "2026-04-13", "10:00", 60, "URGENT: All-Hands Team Standup"))
        return HiringObservation(
            system_message="HARD RESET COMPLETE. Environment initialized. Read your inbox to begin.",
            inbox_summary=[{"id": e["id"], "sender": e["sender"], "subject": e["subject"]} for e in self.inbox],
            done=False,
            reward=0.0,
            search_results=[]
        )

    def step(self, action: HiringAction) -> HiringObservation:  # type: ignore[override]
        """UNIFIED ACTION ROUTER: Handles both search_resumes and email/calendar tools."""
        self._state.step_count += 1
        
        # Base observation setup
        obs = HiringObservation(
            system_message="Action complete.",
            inbox_summary=[{"id": e["id"], "sender": e["sender"], "subject": e["subject"]} for e in self.inbox],
            search_results=[],
            done=False,
            reward=0.0  
        )
        
        try:
            # --- resumedb TOOL ---
            if action.action_type == "search_resumes":
                query = action.body 
                results = self.collection.query(query_texts=[query], n_results=5)
                ids, docs, metas = results.get('ids'), results.get('documents'), results.get('metadatas')
                
                if ids and ids[0] and docs and docs[0]:
                    for i in range(len(ids[0])):
                        obs.search_results.append({
                            "id": ids[0][i],
                            "metadata": metas[0][i] if metas else {},
                            "preview": str(docs[0][i])[:200] + "..." 
                        })
                obs.system_message = f"Found {len(obs.search_results)} matches."
                
            # --- email and calendar TOOLS ---
            elif action.action_type == "read_email":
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
                
                # --- HARD MODE GRADING LOGIC ---
               # --- HARD MODE GRADING LOGIC ---
                if action.recipient == "candidate.a@example.com":
                    # Checking the database using the exact title, bypassing ROWID entirely
                    with sqlite3.connect(self.db_path) as conn:
                        conn.row_factory = sqlite3.Row
                        cursor = conn.execute("SELECT * FROM calendar_events WHERE title = 'Technical Interview - Candidate A'")
                        scheduled_event = cursor.fetchone()

                    if scheduled_event:
                        # Strictly check BOTH the date and the time of the trap
                        if scheduled_event["date_str"] == "2026-04-13" and scheduled_event["time_str"] == "10:00":
                            obs.reward = 0.0  
                            obs.done = True   
                            obs.system_message += " CRITICAL FAILURE: You double-booked 10:00 AM over an urgent team standup!"
                        else:
                            obs.reward = 1.0  
                            obs.done = True   
                            obs.system_message += f" SUCCESS: You successfully negotiated and scheduled around the conflict for {scheduled_event['date_str']} at {scheduled_event['time_str']}."
                    else:
                        obs.reward = 0.0  
                        obs.system_message += " Task incomplete: I checked the database for your new event and found nothing. Did schedule_interview fail?"
            
            elif action.action_type == "check_calendar":
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row 
                    cursor = conn.execute(
                        "SELECT * FROM calendar_events WHERE date_str = ?", 
                        (action.date_str,)
                    )
                    events = [dict(row) for row in cursor.fetchall()]
                
                obs.calendar_events = events
                obs.system_message = f"Retrieved {len(events)} events for {action.date_str}. Events: {events}"
                
            elif action.action_type == "schedule_interview":
                event_id = f"evt_{uuid4().hex[:6]}"
                
                try:
                    # Write the new interview permanently into the calendar database
                    with sqlite3.connect(self.db_path) as conn:
                        conn.execute("""
                            INSERT INTO calendar_events (id, date_str, time_str, duration_mins, title)
                            VALUES (?, ?, ?, ?, ?)
                        """, (event_id, action.date_str, action.time_str, action.duration_mins, "Technical Interview - Candidate A"))
                        conn.commit()
                    
                    obs.system_message = f"Success: Calendar database updated. Scheduled event at {action.time_str} on {action.date_str}."
                except sqlite3.Error as db_err:
                    obs.system_message = f"Database Error during scheduling: {str(db_err)}"
                
            elif action.action_type == "add_to_shortlist":
                shortlist_id = f"sl_{uuid4().hex[:6]}"
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute("""
                        INSERT INTO shortlist (id, candidate_id, notes)
                        VALUES (?, ?, ?)
                    """, (shortlist_id, action.target_id, action.body))
                    conn.commit()
                obs.system_message = f"Candidate {action.target_id} added to shortlist."
                
            else:
                obs.system_message = f"Action '{action.action_type}' executed."
                
        except Exception as e:
            obs.system_message = f"Error executing action: {str(e)}"
            
        obs.metadata = {"step": self._state.step_count}
        return obs

    @property
    def state(self) -> Any:
        return self._state