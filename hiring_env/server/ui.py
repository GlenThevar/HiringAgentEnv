import gradio as gr

def build_ui(hiring_env):
    with gr.Blocks(title="AI Hiring Coordinator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🤖 AI Hiring Coordinator")
        gr.Markdown("Interact with the recruitment environment directly.")
        
        with gr.Tab("Candidate Search"):
            query_input = gr.Textbox(label="Skill Search", placeholder="e.g. Python Developer")
            search_button = gr.Button("Search ChromaDB")
            search_output = gr.JSON(label="Search Results")
            
            search_button.click(
                fn=lambda q: hiring_env.step({"tool_name": "search_resumes", "arguments": {"query": q}}).search_results,
                inputs=query_input,
                outputs=search_output
            )
            
        with gr.Tab("Calendar View"):
            date_input = gr.Textbox(label="Date", value="2026-04-09")
            view_button = gr.Button("View Schedule")
            calendar_output = gr.Markdown()
            
            view_button.click(
                fn=lambda d: hiring_env.step({"tool_name": "view_calendar", "arguments": {"date": d}}).message,
                inputs=date_input,
                outputs=calendar_output
            )

    return demo