# hiring_env/server/messaging/chat_models.py
from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class ChatMessage(BaseModel):
    """Blueprint for a single chat message."""
    sender: str
    message: str

class ChatActionRequest(BaseModel):
    """Blueprint for what the AI asks your module to do."""
    action_type: str = Field(..., description="'read_chat' or 'send_chat'")
    channel: str = Field(default="#hr-general", description="The chat channel")
    text_content: Optional[str] = Field(default=None, description="The message to send")

class ChatResponse(BaseModel):
    """Blueprint for what your module hands back to the AI."""
    system_message: str
    messages: Optional[List[ChatMessage]] = None
    reward: float = 0.0
    task_complete: bool = False