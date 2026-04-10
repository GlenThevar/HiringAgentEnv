# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import gradio as gr

try:
    from openenv.core.env_server.http_server import create_app
    from .ui import build_ui
except Exception as e:  
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from ..models import HiringAction, HiringObservation
    from .env import HiringEnvironment
except ModuleNotFoundError:
    from models import HiringAction, HiringObservation
    from hiring_env.server.env import HiringEnvironment


# Create the app with web interface and README integration
app = create_app(
    HiringEnvironment,
    HiringAction,
    HiringObservation,
    env_name="hiring_env",
    max_concurrent_envs=1,  # increase this number to allow more concurrent WebSocket sessions
)

ui_blocks = build_ui(HiringEnvironment)
app = gr.mount_gradio_app(app, ui_blocks, path="/")

def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)
