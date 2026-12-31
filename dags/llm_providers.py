"""
Calls to the language model, kept apart from the report logic.

Each provider function takes the system prompt, the conversation so far (user and
assistant turns) and the Pydantic model the reply should match, and returns a
Reply. Validating the reply and retrying are the caller's job.

SDKs are imported inside each function, so importing this module (which happens
when the Quarto report is rendered) needs no LLM library.

The cloud providers read their API key from an environment variable, which
summarize_session.py loads from dags/.env.
"""

import os
from dataclasses import dataclass

from pydantic import BaseModel

# Upper limit on a cloud reply, including any reasoning tokens
MAX_OUTPUT_TOKENS = 16000

OLLAMA_OPTIONS = {"temperature": 0.2, "num_ctx": 16384}

# Claude models that accept fallbacks="default" (retry elsewhere if declined)
CLAUDE_FALLBACK_MODELS = (
    "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5",
    "claude-opus-5", "claude-sonnet-5-5",
)


class LLMError(Exception):
    """The provider could not return a reply."""


@dataclass
class Reply:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    model: str  # the model that answered, as reported by the provider


def api_key(variable: str) -> str:
    key = os.environ.get(variable)
    if not key:
        raise LLMError(f"{variable} is not set; add it to dags/.env")
    return key


def ask_ollama(
    system: str,
    messages: list[dict],
    schema: type[BaseModel],
    model: str,
    think: bool = True,
) -> Reply:
    """Ask a local Ollama model."""
    import ollama

    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "system", "content": system}, *messages],
            format=schema.model_json_schema(),
            think=think,
            options=OLLAMA_OPTIONS,
        )
    except (ConnectionError, ollama.ResponseError) as e:
        raise LLMError(str(e)) from e
    return Reply(
        response.message.content or "",
        response.prompt_eval_count,
        response.eval_count,
        response.model or model,
    )


def ask_anthropic(
    system: str,
    messages: list[dict],
    schema: type[BaseModel],
    model: str,
    effort: str | None = "medium",
) -> Reply:
    """Ask an Anthropic Claude model."""
    import anthropic

    key = api_key("ANTHROPIC_API_KEY")
    # transform_schema moves limits the API rejects (maxLength etc.) into descriptions
    output_config = {
        "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema)}
    }
    if effort:  # set to null in config.yml for models without an effort setting
        output_config["effort"] = effort
    fallback = {}
    if model in CLAUDE_FALLBACK_MODELS:
        fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    try:
        with anthropic.Anthropic(api_key=key) as client:
            response = client.beta.messages.create(
                model=model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system,
                messages=messages,
                output_config=output_config,
                **fallback,
            )
    except anthropic.AnthropicError as e:
        raise LLMError(str(e)) from e

    text = "".join(block.text for block in response.content if block.type == "text")
    if response.stop_reason != "end_turn" or not text:
        raise LLMError(f"no complete reply (stop reason: {response.stop_reason})")
    usage = response.usage
    return Reply(text, usage.input_tokens, usage.output_tokens, response.model)


def ask_openai(
    system: str,
    messages: list[dict],
    schema: type[BaseModel],
    model: str,
) -> Reply:
    """Ask an OpenAI GPT model."""
    import openai

    key = api_key("OPENAI_API_KEY")
    try:
        with openai.OpenAI(api_key=key) as client:
            response = client.responses.create(
                model=model,
                instructions=system,
                input=messages,
                text={"format": {
                    "type": "json_schema",
                    "name": "report",
                    "strict": True,
                    "schema": schema.model_json_schema(),
                }},
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,  # don't keep the response on OpenAI's side
            )
    except openai.OpenAIError as e:
        raise LLMError(str(e)) from e

    if response.status != "completed" or not response.output_text:
        reason = response.incomplete_details or response.error or "refused or empty"
        raise LLMError(f"no complete reply (status: {response.status}, {reason})")
    usage = response.usage
    return Reply(response.output_text, usage.input_tokens, usage.output_tokens, response.model)


def ask_gemini(
    system: str,
    messages: list[dict],
    schema: type[BaseModel],
    model: str,
) -> Reply:
    """Ask a Google Gemini model."""
    import httpx
    from google import genai
    from google.genai import errors, types

    key = api_key("GEMINI_API_KEY")
    # Gemini calls the assistant role "model"
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in messages
    ]
    try:
        with genai.Client(api_key=key) as client:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_json_schema=schema.model_json_schema(),
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                ),
            )
    except (errors.APIError, httpx.HTTPError) as e:
        raise LLMError(str(e)) from e

    # A blocked prompt comes back with no candidates at all
    if not response.candidates:
        raise LLMError(f"no reply ({response.prompt_feedback})")
    finish = response.candidates[0].finish_reason
    if finish != types.FinishReason.STOP or not response.text:
        raise LLMError(f"no complete reply (finish reason: {finish})")
    usage = response.usage_metadata
    # Reasoning tokens are billed as output but counted separately
    output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    served = response.model_version or model
    return Reply(response.text, usage.prompt_token_count, output_tokens, served)


PROVIDERS = {
    "ollama": ask_ollama,
    "anthropic": ask_anthropic,
    "openai": ask_openai,
    "gemini": ask_gemini,
}

# Settings config.yml can't change, listed here so they can be logged
FIXED_SETTINGS = {
    "ollama": OLLAMA_OPTIONS,
    "anthropic": {"max_output_tokens": MAX_OUTPUT_TOKENS},
    "openai": {"max_output_tokens": MAX_OUTPUT_TOKENS},
    "gemini": {"max_output_tokens": MAX_OUTPUT_TOKENS},
}

# Used unless config.yml overrides them under llm_settings
DEFAULT_SETTINGS = {
    "ollama": {"model": "qwen3.5:latest", "think": True},
    "anthropic": {"model": "claude-opus-5-5", "effort": "medium"},
    "openai": {"model": "gpt-6.2-astra"},
    "gemini": {"model": "gemini-4-hydrogen"},
}
