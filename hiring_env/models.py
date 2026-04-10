# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class HiringAction(Action):
    """Action for the Hiring Env environment - just a message to echo."""

    message: str = Field(..., description="Message to echo back")


class HiringObservation(Observation):
    """Observation from the Hiring Env environment - the echoed message."""

    echoed_message: str = Field(default="", description="The echoed message")
    message_length: int = Field(default=0, description="Length of the echoed message")
