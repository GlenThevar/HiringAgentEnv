# hiring_env/server/messaging/chat_manager.py
from typing import Dict, List
try:
    from .chat_models import ChatMessage, ChatActionRequest, ChatResponse
except ImportError:
    # For local testing if running directly
    from chat_models import ChatMessage, ChatActionRequest, ChatResponse

class ChatManager:
    def __init__(self):
        self.channels: Dict[str, List[ChatMessage]] = {}
        self.reset()

    def reset(self):
        """Sets up the initial trap/trigger for the AI."""
        self.channels = {
            "#hr-general": [
                ChatMessage(
                    sender="Manager_Sarah", 
                    message="Hey AI, check Candidate A's resume. If they know Python, look at our calendar, schedule them for tomorrow, and reply here to confirm."
                )
            ]
        }

    def process_action(self, action: ChatActionRequest) -> ChatResponse:
        """The main router for just your messaging feature."""
        channel_name = action.channel
        
        # Make sure the channel exists
        if channel_name not in self.channels:
            self.channels[channel_name] = []

        if action.action_type == "read_chat":
            return ChatResponse(
                system_message=f"Read {len(self.channels[channel_name])} messages from {channel_name}.",
                messages=self.channels[channel_name]
            )

        elif action.action_type == "send_chat":
            if not action.text_content:
                return ChatResponse(system_message="Error: Cannot send an empty message.")
            
            # Save the AI's message
            self.channels[channel_name].append(
                ChatMessage(sender="AI_Agent", message=action.text_content)
            )
            
            # Run the Master Grader
            return self._grade_response(action.text_content, channel_name)
            
        return ChatResponse(system_message="Unknown chat action.")

    def _grade_response(self, text: str, channel: str) -> ChatResponse:
        """Strict Hackathon Grader: Checks if the AI solved the whole workflow."""
        text_lower = text.lower()
        
        # Did the AI mention the candidate, the skill, and the time?
        if "candidate a" in text_lower and "python" in text_lower and "10:00" in text_lower:
            return ChatResponse(
                system_message=f"Message sent to {channel}. SUCCESS: Workflow complete!",
                reward=1.0,
                task_complete=True
            )
        else:
            return ChatResponse(
                system_message=f"Message sent to {channel}. (Task incomplete, keep trying).",
                reward=0.0,
                task_complete=False
            )

# ==========================================
# LOCAL TESTING BLOCK
# Run `python chat_manager.py` to test your code!
# ==========================================
if __name__ == "__main__":
    print("--- Testing Chat Manager ---")
    chat = ChatManager()
    
    # 1. Test Reading
    read_req = ChatActionRequest(action_type="read_chat", channel="#hr-general")
    read_res = chat.process_action(read_req)
    print(f"\n1. AI Reads Chat:\n{read_res.messages[0].sender}: {read_res.messages[0].message}")
    
    # 2. Test Failing the Grader
    bad_send = ChatActionRequest(action_type="send_chat", text_content="I scheduled Candidate A.")
    bad_res = chat.process_action(bad_send)
    print(f"\n2. AI Sends Bad Reply:\nReward: {bad_res.reward} | Complete: {bad_res.task_complete}")
    
    # 3. Test Passing the Grader
    good_send = ChatActionRequest(action_type="send_chat", text_content="Candidate A knows Python. Scheduled for 10:00.")
    good_res = chat.process_action(good_send)
    print(f"\n3. AI Sends Good Reply:\nReward: {good_res.reward} | Complete: {good_res.task_complete}")