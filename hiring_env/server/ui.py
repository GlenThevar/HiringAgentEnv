import gradio as gr
import os
import uuid
import shutil

try:
    from hiring_env.models import HiringAction
except ImportError:
    from models import HiringAction

def build_ui(hiring_env):
    theme = gr.themes.Soft(primary_hue="blue").set(
        body_background_fill="*neutral_950",
        block_background_fill="*neutral_900",
    )

    with gr.Blocks(js="() => { document.body.classList.add('dark'); }", theme=theme) as demo:
        gr.Markdown("# AI Hiring Coordinator")
        
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tab("Upload Resumes"):
                    gr.Markdown("### Add New Candidate")
                    name_input = gr.Textbox(label="Candidate Name", placeholder="Glen Thevar")
                    file_input = gr.File(label="Resume (PDF)", file_types=[".pdf"])
                    upload_btn = gr.Button("Index into Vector DB", variant="primary")
                    upload_status = gr.Textbox(label="Status")

                with gr.Tab("Search Candidates"):
                    gr.Markdown("### Semantic Search")
                    query_input = gr.Textbox(label="Query", placeholder="e.g., Candidates with AWS and Python experience")
                    search_btn = gr.Button("Search")
                    search_results = gr.JSON(label="Vector DB Results")

            with gr.Column(scale=1):
                gr.Markdown("### Environment Stats")
                stats_display = gr.Number(
                    label="Indexed Resumes", 
                    value=lambda: hiring_env.state.indexed_count, 
                    interactive=False
                )
                refresh_btn = gr.Button("Refresh Stats")

        def handle_upload(name, file_obj):
            if not name or not file_obj:
                return "Error: Missing Name or File.", hiring_env.state.indexed_count
            
            file_id = f"{uuid.uuid4()}_{os.path.basename(file_obj.name)}"
            dest_path = os.path.join(hiring_env.upload_dir, file_id)
            shutil.copy(file_obj.name, dest_path)
            
            try:
                hiring_env.ingest_pdf(file_id, name)
                return f"{name} indexed successfully.", hiring_env.state.indexed_count
            except Exception as e:
                return f"Error: {str(e)}", hiring_env.state.indexed_count

        upload_btn.click(
            fn=handle_upload,
            inputs=[name_input, file_input],
            outputs=[upload_status, stats_display]
        )

        def handle_search(q):
            action = HiringAction(tool_name="search_resumes", arguments={"query": q})
            observation = hiring_env.step(action)
            return observation.search_results

        search_btn.click(
            fn=handle_search,
            inputs=query_input,
            outputs=search_results
        )

        refresh_btn.click(
            fn=lambda: hiring_env.state.indexed_count,
            outputs=stats_display
        )

    return demo