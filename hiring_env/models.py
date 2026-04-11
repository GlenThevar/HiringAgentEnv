# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field
from typing import Dict, Any, Literal, Optional, List


class HiringAction(Action):

    tool_name: Literal["search_resumes"] = Field(
        ..., 
        description="The tool to execute"
    )
    
    arguments: Dict[str, Any] = Field(
        ..., 
        description=(
            "Arguments for the tool. \n"
            "- search_resumes: {'query': str}\n"
        ),
    )


class HiringObservation(Observation):

    message: str = Field(..., description="Success/Error status message")
    reward: float = 0.0
    search_results: Optional[List[Dict[str, Any]]] = Field(
        default=None, 
        description="List of matching candidates (if searching) or calendar slots (if viewing)"
    )


class HiringState(State):

    indexed_count: int = Field(default=0, description="Number of resumes currently in the Vector DB")
    is_done: bool = Field(default=False, description="Whether the session is complete")