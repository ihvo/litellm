"""
GitHub Copilot Responses API Example

This example demonstrates how to use the Responses API with GitHub Copilot models.
It shows various features including streaming, vision support, and multi-turn conversations.

Prerequisites:
1. GitHub Copilot subscription
2. GitHub CLI installed and authenticated: `gh auth login --scopes copilot`
   OR
3. Set GITHUB_COPILOT_API_KEY environment variable
"""

import asyncio
import os
import sys
sys.path.insert(0, os.path.abspath("../.."))

import litellm
from typing import AsyncGenerator

# Enable debug logging (optional)
# litellm.set_verbose = True


async def basic_response_example():
    """Basic non-streaming response example"""
    print("\n=== Basic Response Example ===")

    response = await litellm.aresponses(
        model="github_copilot/gpt-4o",
        input="What are the benefits of using Python for data science?"
    )

    print(f"Response ID: {response.id}")
    print(f"Status: {response.status}")
    print(f"Content: {response.choices[0].message.content}")
    print(f"Usage: {response.usage}")


async def streaming_response_example():
    """Streaming response example"""
    print("\n=== Streaming Response Example ===")

    response = await litellm.aresponses(
        model="github_copilot/gpt-4o",
        input="Write a short poem about coding",
        stream=True
    )

    print("Streaming response:")
    async for chunk in response:
        if chunk.type == "content.text.delta":
            # Print text chunks as they arrive
            print(chunk.text, end="", flush=True)
        elif chunk.type == "response.completed":
            # Final response with usage info
            print(f"\n\nCompleted! Usage: {chunk.usage}")


async def multi_turn_conversation_example():
    """Multi-turn conversation example"""
    print("\n=== Multi-turn Conversation Example ===")

    conversation = [
        {
            "type": "message",
            "role": "user",
            "content": "I'm learning Python. What should I focus on first?"
        },
        {
            "type": "message",
            "role": "assistant",
            "content": "For Python beginners, I recommend focusing on: 1) Basic syntax and data types, 2) Control flow (if/else, loops), 3) Functions, 4) Data structures (lists, dictionaries)"
        },
        {
            "type": "message",
            "role": "user",
            "content": "Great! Can you give me a simple exercise for practicing functions?"
        }
    ]

    response = await litellm.aresponses(
        model="github_copilot/gpt-4o",
        input=conversation
    )

    print("Assistant's response to the conversation:")
    print(response.choices[0].message.content)


async def reasoning_model_example():
    """Example using reasoning models (if available)"""
    print("\n=== Reasoning Model Example ===")

    try:
        response = await litellm.aresponses(
            model="github_copilot/o1-mini",
            input="Explain step by step how to solve: If a train travels 120 miles in 2 hours, and then 180 miles in 3 hours, what is its average speed for the entire journey?",
            reasoning_effort="medium"  # Optional parameter for reasoning models
        )

        print("Reasoning response:")
        print(response.choices[0].message.content)
    except Exception as e:
        print(f"Reasoning model not available or error: {e}")


async def vision_example():
    """Example with vision support (image analysis)"""
    print("\n=== Vision Example (Simulated) ===")

    # This is a simulated example - replace with actual image data
    input_with_image = [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "text", "text": "What do you see in this image?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,/9j/4AAQ..."  # Replace with actual base64 image
                    }
                }
            ]
        }
    ]

    print("Note: This would analyze an image if provided")
    print("The implementation automatically sets Copilot-Vision-Request header")


async def response_management_example():
    """Example of managing responses (get, cancel, delete)"""
    print("\n=== Response Management Example ===")

    # Create a response
    response = await litellm.aresponses(
        model="github_copilot/gpt-4o",
        input="Count slowly from 1 to 100",
        stream=True
    )

    response_id = None
    count = 0

    # Get first few chunks then cancel
    async for chunk in response:
        if chunk.type == "response.created":
            response_id = chunk.id
            print(f"Created response: {response_id}")
        elif chunk.type == "content.text.delta":
            print(chunk.text, end="", flush=True)
            count += 1
            if count > 5:  # Cancel after a few chunks
                break

    if response_id:
        print("\n\nCancelling response...")
        try:
            # Cancel the ongoing response
            cancelled = await litellm.acancel_response(
                response_id=response_id,
                custom_llm_provider="github_copilot"
            )
            print(f"Response cancelled: {cancelled.status}")

            # Get response status
            status = await litellm.aget_response(
                response_id=response_id,
                custom_llm_provider="github_copilot"
            )
            print(f"Response status after cancel: {status.status}")

            # Delete the response
            deleted = await litellm.adelete_response(
                response_id=response_id,
                custom_llm_provider="github_copilot"
            )
            print(f"Response deleted: {deleted.deleted}")
        except Exception as e:
            print(f"Response management error: {e}")


async def enterprise_example():
    """Example for GitHub Enterprise users"""
    print("\n=== Enterprise Configuration Example ===")

    # For GitHub Enterprise, set your custom base URL
    # os.environ["GITHUB_COPILOT_API_BASE"] = "https://api.enterprise.githubcopilot.com"

    print("Enterprise users can set GITHUB_COPILOT_API_BASE environment variable")
    print("The implementation will automatically use the enterprise endpoint")


async def error_handling_example():
    """Example of error handling"""
    print("\n=== Error Handling Example ===")

    from litellm.exceptions import AuthenticationError, APIError

    try:
        # This might fail if not authenticated
        response = await litellm.aresponses(
            model="github_copilot/gpt-4o",
            input="Test authentication"
        )
        print("Authentication successful!")
    except AuthenticationError as e:
        print(f"Authentication failed: {e}")
        print("Please run: gh auth login --scopes copilot")
    except APIError as e:
        print(f"API error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")


async def main():
    """Run all examples"""
    print("GitHub Copilot Responses API Examples")
    print("=" * 50)

    # Run examples
    await basic_response_example()
    await streaming_response_example()
    await multi_turn_conversation_example()
    await reasoning_model_example()
    await vision_example()
    await response_management_example()
    await enterprise_example()
    await error_handling_example()

    print("\n" + "=" * 50)
    print("Examples completed!")


if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())