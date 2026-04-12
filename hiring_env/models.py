from typing import Optional, List, Dict, Any
from pydantic import Field
from openenv.core.env_server.types import Observation, Action, State

class HiringAction(Action):
    """The strict JSON form the AI must fill out to take an action."""
    action_type: str = Field(description="The tool to use: read_email, send_email, check_calendar, schedule_interview, search_resumes,add_to_shortlist")
    
    # Email & Resume fields
    target_id: Optional[str] = Field(default=None, description="The ID of the email to read.")
    recipient: Optional[str] = Field(default=None, description="Who to send the email to.")
    subject: Optional[str] = Field(default=None, description="Subject of the email.")
    body: Optional[str] = Field(default=None, description="Body of the email, or search query for resumes.")
    
    # Calendar fields
    date_str: Optional[str] = Field(default=None, description="Date in YYYY-MM-DD format.")
    time_str: Optional[str] = Field(default=None, description="Time in HH:MM format.")
    duration_mins: Optional[int] = Field(default=None, description="Duration of interview in minutes.")

class HiringObservation(Observation):
    """What the environment sends back to the AI."""
    system_message: str = Field(default="", description="Feedback from the environment.")
    inbox_summary: List[Dict[str, str]] = Field(default_factory=list, description="List of emails in inbox.")
    current_email_content: Optional[str] = Field(default=None, description="Content of the opened email.")
    search_results: List[Dict[str, Any]] = Field(default_factory=list, description="Results from ChromaDB resume search.")
    calendar_events: List[Dict[str, Any]] = Field(default_factory=list, description="Events on the requested date.")
    
    # Standard RL/Hackathon grading fields
    reward: float = Field(default=0.0)
    done: bool = Field(default=False)
    metadata: Dict[str, Any] = Field(default_factory=dict)

class HiringState(State):
    """The internal state of the environment."""
    indexed_count: int = 0