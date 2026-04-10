import gradio as gr

def build_ui(hiring_env):
    with gr.Blocks(title="AI Hiring Coordinator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# AI Hiring Coordinator")
        gr.Markdown("Manage resumes, search candidates, and coordinate interviews.")
        
        with gr.Tab("Upload Resumes"):
            gr.Markdown("### Add new candidates to the database")
            with gr.Row():
                name_input = gr.Textbox(label="Candidate Name", placeholder="e.g. Glen Thevar")
                file_input = gr.File(label="Upload Resume (PDF)", file_types=[".pdf"])
            
            upload_button = gr.Button("Index Candidate", variant="primary")
            upload_status = gr.Textbox(label="Status")

            def handle_upload(name, file_obj):
                if not name or not file_obj:
                    return "Error: Please provide both a name and a PDF file."
                
                import uuid
                import shutil
                import os
                
                file_id = f"{uuid.uuid4()}_{os.path.basename(file_obj.name)}"
                dest_path = os.path.join(hiring_env.upload_dir, file_id)
                
                shutil.copy(file_obj.name, dest_path)
                
                try:
                    hiring_env.ingest_pdf(file_id, name)
                    return f"{name} has been successfully indexed into ChromaDB."
                except Exception as e:
                    return f"Upload failed: {str(e)}"

            upload_button.click(
                fn=handle_upload,
                inputs=[name_input, file_input],
                outputs=upload_status
            )


    return demo