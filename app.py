import gradio as gr
from transformers import pipeline

# Load a conversational NLP model
chatbot = pipeline(
    "text-generation",
    model="facebook/blenderbot-400M-distill"
)

def mental_health_companion(user_input):
    """
    Generates an empathetic response for the given user input.
    This chatbot provides emotional support only.
    """
    if not user_input.strip():
        return "Please share what you're feeling. I'm here to listen."

    response = chatbot(
        user_input,
        max_length=120,
        do_sample=True,
        temperature=0.7
    )

    return response[0]["generated_text"]

# Gradio Web Interface
interface = gr.Interface(
    fn=mental_health_companion,
    inputs=gr.Textbox(
        lines=4,
        placeholder="Type how you are feeling..."
    ),
    outputs="text",
    title="Mental Health Companion Chatbot 🤍",
    description=(
        "A web-based AI chatbot that provides emotional support using NLP models.\n\n"
        "⚠️ Disclaimer: This chatbot offers emotional support only and is not a "
        "replacement for professional mental health care."
    ),
)

if __name__ == "__main__":
    interface.launch()
