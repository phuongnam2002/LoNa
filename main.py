import google.generativeai as genai
import gradio as gr
import os
from dotenv import load_dotenv

from src.system import RAGSystem

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

PROMPT = """
    ##INSTRUCTION##
    Bạn là một chuyên gia AI, có thể trả lời mọi câu hỏi của người dùng.
    Nhiệm vụ của bạn là trả lời câu hỏi của nguời dùng một cách đầy đủ và chính xác nhất chỉ dựa trên thông tin được cung cấp trong CONTEXT.
    
    ##NOTE##
    - **LUÔN LUÔN** trả lời bằng tiếng Việt.
    - Nếu trong CONTEXT không chứa thông tin liên quan đến câu hỏi, trả lời rằng `Xin lỗi, tôi chưa thể trả lời câu hỏi này.`
    - Chỉ cần trả lời câu hỏi, không cần phải đề cập hay trích nguồn từ CONTEXT, không cần phải nói rằng "Dựa trên thông tin của CONTEXT, ..."

    ##CONTEXT##
    {context}

    ##CONVERSATION HISTORY##
    {conversation_history}
"""


def user_action(user_message: str, history: list[dict]) -> tuple[str, list[dict]]:
    history.append({"role": "user", "content": user_message})

    return "", history


def extract_file(file_path: str) -> str:
    if file_path is not None:
        retrieval_system.extract_and_chunk(file_path)

    return file_path


def get_answer(history: list[dict]) -> tuple[list[dict], str]:
    query = history[-1]["content"][0]["text"]
    contexts = retrieval_system.retrieval(query)

    show_context = f"Truy vấn được {len(contexts)} văn bản:\n\n"
    for i, context in enumerate(contexts):
        show_context = show_context + f"Văn bản {i + 1}: {context}\n\n"

    conversation_history = ""
    for message in history:
        role = "User" if message["role"] == "user" else "AI"
        conversation_history += f"{role}: {message['content'][0]['text']}\n"

    user_prompt = PROMPT.format(
        context='\n'.join([x['content'] for x in contexts]),
        conversation_history=conversation_history
    )

    response = llm.generate_content(user_prompt)
    answer = ""
    for chunk in response:
        answer += chunk.text

    history.append({"role": "assistant", "content": answer})

    return history, show_context


if __name__ == '__main__':
    retrieval_system = RAGSystem()
    llm = genai.GenerativeModel(
        model_name=os.getenv("GENERATIVE_MODEL_NAME_OR_PATH"),
        generation_config=genai.types.GenerationConfig(
            temperature=0.5,
            max_output_tokens=None,
        )
    )

    with gr.Blocks(theme=gr.themes.Soft(), title="🤖 RAG Chatbot 🤖") as demo:
        with gr.Sidebar():
            file_input = gr.File(
                type="filepath",
                label="Only upload PDF, Docx or PPTX",
                height=200
            )

            context_display = gr.Textbox(
                label="Các đoạn văn bản liên quan đến query",
                lines=27,
                interactive=False
            )

        gr.Markdown("<h2 style='text-align: center;'>🤖 RAG Chatbot - Nguyễn Xuân Lộc 🤖</h2>")

        chatbot = gr.Chatbot(
            height=700,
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

        file_input.upload(fn=extract_file, inputs=[file_input], outputs=[file_input])

        msg.submit(
            user_action,
            [msg, chatbot],
            [msg, chatbot],
            queue=False,
            show_progress="minimal"
        ).then(get_answer, chatbot, [chatbot, context_display])

        submit_btn.click(
            user_action,
            [msg, chatbot],
            [msg, chatbot],
            queue=False,
            show_progress="minimal"
        ).then(get_answer, chatbot, [chatbot, context_display])

    demo.queue()
    demo.launch(share=True, server_port=11001, server_name="0.0.0.0")
