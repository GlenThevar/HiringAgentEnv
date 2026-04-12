# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hiring Env Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import HiringAction, HiringObservation


class HiringEnv(
    EnvClient[HiringAction, HiringObservation, State]
):
    """
    Client for the Hiring Env Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with HiringEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.echoed_message)
        ...
        ...     result = client.step(HiringAction(message="Hello!"))
        ...     print(result.observation.echoed_message)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = HiringEnv.from_docker_image("hiring_env-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(HiringAction(message="Test"))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: HiringAction) -> Dict:
        """
        Convert HiringAction to JSON payload for step message.

        Args:
            action: HiringAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return action.model_dump()

    def _parse_result(self, payload: Dict) -> StepResult[HiringObservation]:
        """
        Parse server response into StepResult[HiringObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with HiringObservation
        """
        obs_data = payload.get("observation", {})
        observation = HiringObservation(
            system_message=obs_data.get("system_message", ""),
            inbox_summary=obs_data.get("inbox_summary", []),
            current_email_content=obs_data.get("current_email_content"),
            search_results=obs_data.get("search_results", []),
            calendar_events=obs_data.get("calendar_events", []),
            done=payload.get("done", False),
            reward=payload.get("reward", 0.0),
            metadata=obs_data.get("metadata", {})
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )