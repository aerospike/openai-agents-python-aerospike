from openai.types.responses import ResponseOutputMessage, ResponseOutputText


def get_text_message(content: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="synthetic-message",
        type="message",
        role="assistant",
        content=[ResponseOutputText(text=content, type="output_text", annotations=[])],
        status="completed",
    )
