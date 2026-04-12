# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import gradio as gr
import os
import uuid
import shutil
import gradio as gr
from fastapi import UploadFile, File, Form, HTTPException

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from ..models import HiringAction, HiringObservation
    from .env import HiringEnvironment
    from .ui import build_ui
except ModuleNotFoundError:
    from models import HiringAction, HiringObservation
    from hiring_env.server.env import HiringEnvironment
    from hiring_env.server.ui import build_ui


hiring_env = HiringEnvironment()

app = create_app(
    lambda: hiring_env,
    HiringAction,
    HiringObservation,
    env_name="hiring_env",
    max_concurrent_envs=1,  
)

@app.post("/upload")
async def upload_resume(
    candidate_name: str = Form(...), 
    file: UploadFile = File(...)
):
    if file.filename and not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_id = f"{uuid.uuid4()}_{file.filename}"
    save_path = os.path.join(hiring_env.upload_dir, file_id)
    
    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        hiring_env.ingest_pdf(file_id, candidate_name)
        
        return {
            "status": "success", 
            "candidate": candidate_name, 
            "file_id": file_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

my_theme = gr.themes.Soft()
ui_blocks = build_ui(hiring_env)
app = gr.mount_gradio_app(app, ui_blocks, path="/", app_kwargs={
    "title": "AI Hiring Coordinator",
    "theme": my_theme
})

def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)
