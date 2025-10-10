# GitHub Copilot - Responses API

## Overview

LiteLLM supports the [Responses API](https://platform.openai.com/docs/api-reference/responses) for GitHub Copilot models, enabling advanced conversational capabilities with streaming support.

The Responses API implementation for GitHub Copilot:
- Uses the same authentication mechanism as chat completions
- Supports both GitHub.com and GitHub Enterprise instances
- Automatically handles API key refresh
- Provides OpenAI-compatible responses

## Quick Start

```python
import litellm

# Basic non-streaming response
response = await litellm.aresponses(
    model="github_copilot/gpt-4o",
    input="Hello, how can I help you today?"
)
print(response.choices[0].message.content)

# Streaming response
response = await litellm.aresponses(
    model="github_copilot/gpt-4o",
    input="Tell me a story",
    stream=True
)

async for chunk in response:
    if chunk.type == "content.text.delta":
        print(chunk.text, end="")
```

## Authentication

The GitHub Copilot Responses API uses the same authentication as chat completions:

1. **Automatic authentication** via GitHub CLI (if logged in)
2. **Manual authentication** by setting the API key

### Using GitHub CLI Authentication

```bash
# Login to GitHub Copilot
gh auth login --scopes copilot

# Use LiteLLM - authentication is automatic
python your_script.py
```

### Manual API Key

```python
import os
os.environ["GITHUB_COPILOT_API_KEY"] = "your-api-key"

# Or pass directly
response = await litellm.aresponses(
    model="github_copilot/gpt-4o",
    input="Hello",
    api_key="your-api-key"
)
```

## Supported Models

All GitHub Copilot models that support the Responses API:

- `github_copilot/gpt-4o`
- `github_copilot/gpt-4o-mini`
- `github_copilot/gpt-5-mini`
- `github_copilot/claude-*` (Claude models)
- `github_copilot/o1-*` (reasoning models)

## Advanced Features

### Multi-turn Conversations

```python
import litellm

# Create a response with conversation history
response = await litellm.aresponses(
    model="github_copilot/gpt-4o",
    input=[
        {"type": "message", "role": "user", "content": "What's the weather like?"},
        {"type": "message", "role": "assistant", "content": "I don't have access to real-time weather data."},
        {"type": "message", "role": "user", "content": "What can you help me with instead?"}
    ]
)
```

### Vision Support

The implementation automatically detects image content and sets the appropriate headers:

```python
response = await litellm.aresponses(
    model="github_copilot/gpt-4o",
    input=[
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
            ]
        }
    ]
)
# Automatically sets Copilot-Vision-Request: true header
```

### Agent vs User Initiated Requests

The implementation automatically determines if a request is user or agent initiated:

```python
# User-initiated (default)
response = await litellm.aresponses(
    model="github_copilot/gpt-4o",
    input="Hello"
)
# Sets X-Initiator: user

# Agent-initiated (detected from content)
response = await litellm.aresponses(
    model="github_copilot/gpt-4o",
    input=[
        {"type": "message", "role": "assistant", "content": "Previous response"},
        {"type": "message", "role": "user", "content": "Continue"}
    ]
)
# Sets X-Initiator: agent
```

## Enterprise Support

For GitHub Enterprise instances:

```python
import os

# Set your enterprise base URL
os.environ["GITHUB_COPILOT_API_BASE"] = "https://api.enterprise.githubcopilot.com"

# Use normally - will use enterprise endpoint
response = await litellm.aresponses(
    model="github_copilot/gpt-4o",
    input="Hello"
)
```

## Response Operations

### Get Response Status

```python
response_id = "resp_123..."
status = await litellm.aget_response(
    response_id=response_id,
    custom_llm_provider="github_copilot"
)
print(status.status)  # "completed", "in_progress", etc.
```

### Cancel Response

```python
cancelled = await litellm.acancel_response(
    response_id=response_id,
    custom_llm_provider="github_copilot"
)
```

### Delete Response

```python
deleted = await litellm.adelete_response(
    response_id=response_id,
    custom_llm_provider="github_copilot"
)
```

## Error Handling

```python
from litellm.exceptions import AuthenticationError

try:
    response = await litellm.aresponses(
        model="github_copilot/gpt-4o",
        input="Hello"
    )
except AuthenticationError as e:
    print(f"Authentication failed: {e}")
    # Handle authentication error - maybe refresh token
```

## Proxy Support

When using LiteLLM Proxy:

```yaml
# config.yaml
model_list:
  - model_name: copilot-gpt4
    litellm_params:
      model: github_copilot/gpt-4o
      # Authentication handled automatically
```

```python
# Use with proxy
response = await litellm.aresponses(
    model="copilot-gpt4",
    input="Hello",
    base_url="http://localhost:4000"
)
```

## Limitations

- Requires GitHub Copilot subscription
- Some features may be limited based on your GitHub Copilot plan
- Enterprise instances may have different model availability

## Related

- [GitHub Copilot Chat Completions](./github_copilot.md)
- [OpenAI Responses API](../openai/responses_api.md)
- [Authentication Guide](./authentication.md)