from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field
from typing import Dict, Any, Literal, Optional, List


class HiringAction(Action):

    tool_name: Literal["search_resumes", "score_candidate"] = Field(
        ..., 
        description="The tool to execute."
    )
    
    arguments: Dict[str, Any] = Field(
        ..., 
        description=(
            "Arguments for the tool. \n"
            "- search_resumes: {'query': str}\n"
            "- score_candidate: {'candidate_id': str, 'job_description': str}\n"
        ),
    )


class HiringObservation(Observation):

    message: str = Field(..., description="Success/Error status message")
    reward: float = 0.0
    
    search_results: Optional[List[Dict[str, Any]]] = Field(
        default=None, 
        description="List of matching candidates (if using search_resumes)."
    )

class HiringState(State):

    indexed_count: int = Field(default=0, description="Number of resumes currently in the Vector DB")
    evaluations_performed: int = Field(default=0, description="Number of candidate evaluations completed")
    is_done: bool = Field(default=False, description="Whether the session is complete")