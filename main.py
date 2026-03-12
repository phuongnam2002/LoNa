import gradio as gr

if __name__ == '__main__':
    with gr.Blocks(theme=gr.themes.Soft(), title="🤖 RAG Chatbot 🤖") as demo:
        with gr.Sidebar():
            file_input = gr.File(type="filepath", height=300)

        gr.Markdown("<h2 style='text-align: center;'>🤖 RAG Chatbot - Nguyễn Xuân Lộc 🤖</h2>")

        chatbot = gr.Chatbot(
            height=600,
            show_label=False,
        )

        with gr.Row():
            msg = gr.Textbox(
                show_label=False,
                placeholder="Nhập câu hỏi của bạn và nhấn Enter...",
                container=False,
                scale=9
            )
            submit_btn = gr.Button("Gửi 🚀", variant="primary", scale=1, min_width=80)

    demo.launch(share=True)
