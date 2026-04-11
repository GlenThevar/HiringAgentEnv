import asyncio
import os
import json
import textwrap
from typing import List, Optional

from openai import OpenAI
from hiring_env.server.client import HiringEnv
from hiring_env.server.models import HiringAction

IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") 
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
TASK_NAME = os.getenv("HIRING_ENV_TASK", "easy_schedule")
BENCHMARK = "hiring_env"

MAX_STEPS = 8
TEMPERATURE = 0.1 # Low temperature for more deterministic tool usage
MAX_TOKENS = 500
SUCCESS_SCORE_THRESHOLD = 0.99 

# For a binary task, the max total reward is just 1.0 
MAX_TOTAL_REWARD = 1.0

# Prompt engineering to force the LLM to use our Action Space format
SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an AI Hiring Assistant. You must complete a specific task by interacting with an environment.
    You have access to the following tools (action_types):
    - "read_email": requires "target_id" (str)
    - "send_email": requires "recipient" (str), "subject" (str), "body" (str)
    - "check_calendar": requires "date_str" (YYYY-MM-DD)
    - "schedule_interview": requires "date_str" (YYYY-MM-DD), "time_str" (HH:MM), "duration_mins" (int)
    
    You MUST respond with ONLY a valid JSON object matching this structure. Do not include markdown blocks or other text.
    {
        "action_type": "your_chosen_action",
        "target_id": "",
        "recipient": "",
        "subject": "",
        "body": "",
        "date_str": "",
        "time_str": "",
        "duration_mins": 0
    }
    """
).strip()

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    # Replace newlines in action string to comply with strict 1-line stdout rule
    clean_action = action.replace('\n', ' ').replace('\r', '')
    print(f"[STEP] step={step} action={clean_action} reward={reward:.2f} done={done_val} error={error_val}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

def get_model_message(client: OpenAI, step: int, system_msg: str, history: List[str]) -> dict:
    history_block = "\n".join(history[-4:]) if history else "None"
    user_prompt = f"Step: {step}\nLast System Message: {system_msg}\nHistory:\n{history_block}\nProvide your next JSON action."
    
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        text = (completion.choices[0].message.content or "").strip()
        
        # Strip markdown JSON wrappers if the model ignores the prompt instruction
        if text.startswith("```json"): 
            text = text[7:]
        if text.endswith("```"): 
            text = text[:-3]
            
        return json.loads(text.strip())
        
    except Exception as exc:
        print(f"[DEBUG] Model request/parse failed: {exc}", flush=True)
        # Fallback action to prevent script crash
        return {"action_type": "check_calendar", "date_str": "2026-04-12"}

async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    
    # Check if we should use Docker or connect to a local running server
    if IMAGE_NAME:
        env = await HiringEnv.from_docker_image(IMAGE_NAME)
    else:
        env = HiringEnv(base_url="http://localhost:8000")

    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        result = env.reset() 
        last_system_msg = result.observation.system_message
        last_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            if result.done: break

            # 1. Get action from LLM as a dictionary
            action_dict = get_model_message(client, step, last_system_msg, history)
            action_str = json.dumps(action_dict)
            
            # 2. Parse dictionary into your Pydantic Model
            action_obj = HiringAction(**action_dict)

            # 3. Execute step in environment
            result = env.step(action_obj)
            obs = result.observation

            reward = result.reward or 0.0
            done = result.done

            rewards.append(reward)
            steps_taken = step
            last_system_msg = obs.system_message

            log_step(step=step, action=action_str, reward=reward, done=done, error=None)
            history.append(f"Step {step}: Action: {action_dict.get('action_type')} -> Result: {last_system_msg}")

            if done: break

        # 4. Binary Scoring Logic
        # If the sum of rewards is >= 1.0, they passed the binary test.
        score = sum(rewards) / MAX_TOTAL_REWARD
        score = min(max(score, 0.0), 1.0) 
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        env.close()
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    asyncio.run(main())