.. _anthropic_api:

Anthropic Messages API (Experimental)
=====================================

LightLLM can expose a ``/v1/messages`` endpoint that speaks the Anthropic
Messages API wire protocol. This is useful if you have client code written
against the Anthropic Python/TypeScript SDK and want to point it at a locally
hosted open-source model without rewriting the client.

Enabling
--------

The ``/v1/messages`` endpoint is always exposed; no extra flag is needed:

.. code-block:: bash

    python -m lightllm.server.api_server \
        --model_dir /path/to/model \
        --port 8088

Using it from the Anthropic SDK
-------------------------------

.. code-block:: python

    import anthropic

    client = anthropic.Anthropic(
        base_url="http://localhost:8088",
        api_key="dummy",
    )
    resp = client.messages.create(
        model="any-name",  # echoed back; LightLLM serves the loaded model
        max_tokens=1024,
        messages=[{"role": "user", "content": "hello"}],
    )
    print(resp.content[0].text)

Streaming works the same way the Anthropic SDK expects:

.. code-block:: python

    with client.messages.stream(
        model="any-name",
        max_tokens=256,
        messages=[{"role": "user", "content": "Count from 1 to 5."}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

Supported features
------------------

- Text generation (streaming and non-streaming)
- System prompts
- Tool use / function calling
- Multi-turn conversations
- Vision (image inputs) via Anthropic content blocks

Known limitations
-----------------

- Prompt caching (``cache_control``) is accepted but ignored; ``cache_*``
  fields in ``usage`` are always zero.
- Extended thinking (``thinking: {"type": "enabled"}``) is supported and
  returned as Anthropic ``thinking`` content blocks. When thinking is enabled,
  ``thinking.budget_tokens`` (a strict integer in ``[0, 2147483647]``) is
  forwarded to ``thinking_token_budget`` unless ``thinking_token_budget``
  (top-level or in ``extra_body``) is explicitly set to a non-null value;
  precedence is top-level ``thinking_token_budget`` >
  ``extra_body.thinking_token_budget`` > ``thinking.budget_tokens``.
  ``max_tokens`` still limits the total output. See
  ``thinking_token_budget`` in :doc:`reasoning_parser` for server requirements
  and constraints (for example, a reasoning parser is required, and finite
  budgets are rejected when ``--disable_thinking_budget`` is set or with
  ``gpt-oss``). When ``thinking.type`` is ``"disabled"``, ``budget_tokens`` is
  validated if present and then ignored. Adaptive thinking
  (``thinking: {"type": "adaptive"}``) is not supported and is ignored on
  ``/v1/messages``.
- The Batch API (``/v1/messages/batches``) and Files API are not implemented.
- Model name is accepted but ignored; LightLLM always serves the model
  loaded via ``--model_dir`` and echoes the requested name back in the response.
- On the streaming path, ``message_start.message.usage.input_tokens`` is
  always ``0`` because the upstream usage chunk arrives after all content
  chunks. Clients that need an accurate prompt-token count should read
  ``message_delta.usage`` at the end of the stream.
