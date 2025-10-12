"""
Integration tests for GitHub Copilot Responses API.

Tests the Responses API implementation for GitHub Copilot provider,
including authentication, streaming, and error handling.
"""
import os
import sys
import pytest
import asyncio
from typing import Optional
from unittest.mock import patch, AsyncMock, MagicMock
import httpx

sys.path.insert(0, os.path.abspath("../.."))
import litellm
from litellm.llms.github_copilot.responses.transformation import (
    GithubCopilotResponsesAPIConfig,
)
from litellm.llms.github_copilot.common_utils import GetAPIKeyError
from litellm.exceptions import AuthenticationError
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.router import GenericLiteLLMParams
from base_responses_api import BaseResponsesAPITest, validate_responses_api_response


class TestGithubCopilotResponsesAPITest(BaseResponsesAPITest):
    """Test class for GitHub Copilot Responses API following base test patterns."""

    def get_base_completion_call_args(self):
        """Get base arguments for standard completion calls."""
        return {
            "model": "github_copilot/gpt-4o",
        }

    def get_base_completion_reasoning_call_args(self):
        """Get base arguments for reasoning model completion calls."""
        return {
            "model": "github_copilot/gpt-5-mini",
        }


@pytest.mark.asyncio
async def test_github_copilot_responses_api_basic():
    """Test basic GitHub Copilot Responses API call with mocked authentication."""
    config = GithubCopilotResponsesAPIConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123456789"
    config.authenticator.get_api_base.return_value = "https://api.githubcopilot.com"

    # Test validate_environment
    headers = {}
    litellm_params = GenericLiteLLMParams()
    updated_headers = config.validate_environment(
        headers=headers,
        model="github_copilot/gpt-4o",
        litellm_params=litellm_params
    )

    # Check that headers were properly set
    assert "Authorization" in updated_headers
    assert updated_headers["Authorization"] == "Bearer gh.test-key-123456789"
    assert "X-Initiator" in updated_headers
    assert updated_headers["X-Initiator"] == "user"

    # Test get_complete_url
    url = config.get_complete_url(api_base=None, litellm_params={})
    assert url == "https://api.githubcopilot.com/responses"


@pytest.mark.asyncio
async def test_github_copilot_responses_api_auth_failure():
    """Test authentication error handling for GitHub Copilot Responses API."""
    config = GithubCopilotResponsesAPIConfig()

    # Mock authenticator to raise an error
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.side_effect = GetAPIKeyError(
        message="Failed to get API key",
        status_code=401
    )

    # Test that validate_environment raises AuthenticationError
    headers = {}
    litellm_params = GenericLiteLLMParams()

    with pytest.raises(AuthenticationError) as exc_info:
        config.validate_environment(
            headers=headers,
            model="github_copilot/gpt-4o",
            litellm_params=litellm_params
        )

    assert "Failed to get API key" in str(exc_info.value)
    assert exc_info.value.llm_provider == "github_copilot"


@pytest.mark.asyncio
async def test_github_copilot_responses_api_custom_base_url():
    """Test GitHub Copilot Responses API with custom base URL."""
    config = GithubCopilotResponsesAPIConfig()

    # Mock authenticator with custom base URL
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.enterprise-key-123"
    config.authenticator.get_api_base.return_value = "https://api.enterprise.githubcopilot.com"

    # Test get_complete_url with dynamic base URL
    url = config.get_complete_url(api_base=None, litellm_params={})
    assert url == "https://api.enterprise.githubcopilot.com/responses"

    # Test with explicit api_base override
    url = config.get_complete_url(
        api_base="https://custom.githubcopilot.com/",
        litellm_params={}
    )
    assert url == "https://custom.githubcopilot.com/responses"


def test_github_copilot_responses_api_supported_params():
    """Test that GitHub Copilot supports expected OpenAI parameters."""
    config = GithubCopilotResponsesAPIConfig()

    # Test standard model
    supported_params = config.get_supported_openai_params("github_copilot/gpt-4o")

    # Should include standard OpenAI Responses API parameters
    assert "input" in supported_params
    assert "model" in supported_params
    assert "extra_headers" in supported_params
    assert "timeout" in supported_params


def test_github_copilot_responses_api_provider_property():
    """Test that the provider property returns correct value."""
    config = GithubCopilotResponsesAPIConfig()

    # Should return GITHUB_COPILOT provider
    from litellm.types.utils import LlmProviders
    assert config.custom_llm_provider == LlmProviders.GITHUB_COPILOT


@pytest.mark.asyncio
async def test_github_copilot_responses_api_with_litellm():
    """Test GitHub Copilot Responses API integration with litellm module."""
    # This test would typically test the full integration with litellm.aresponses()
    # but requires mocking the entire HTTP flow

    with patch("litellm.llms.github_copilot.authenticator.Authenticator") as MockAuth:
        # Setup mock authenticator
        mock_auth_instance = MockAuth.return_value
        mock_auth_instance.get_api_key.return_value = "gh.test-key-123"
        mock_auth_instance.get_api_base.return_value = "https://api.githubcopilot.com"

        # Get the config through litellm's provider system
        from litellm.utils import ProviderConfigManager
        from litellm.types.utils import LlmProviders

        config = ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.GITHUB_COPILOT,
            model="github_copilot/gpt-4o"
        )

        # Verify the correct config class is returned
        assert isinstance(config, GithubCopilotResponsesAPIConfig)


def test_github_copilot_responses_api_fallback_base_url():
    """Test that fallback to default base URL works correctly."""
    config = GithubCopilotResponsesAPIConfig()

    # Mock authenticator returns None for base URL
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key"
    config.authenticator.get_api_base.return_value = None

    # Should fallback to default URL
    url = config.get_complete_url(api_base=None, litellm_params={})
    assert url == "https://api.githubcopilot.com/responses"


def test_github_copilot_responses_api_extra_headers_preserved():
    """Test that extra_headers from config are preserved."""
    config = GithubCopilotResponsesAPIConfig()

    # Mock authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key"

    # Pre-populate headers with extra headers (as they would come from config)
    headers = {
        "editor-version": "vscode/1.104.2",
        "user-agent": "GitHubCopilotChat/0.31.3",
        "editor-plugin-version": "copilot-chat/0.31.3",
        "Copilot-Integration-Id": "vscode-chat"
    }

    # Call validate_environment
    updated_headers = config.validate_environment(
        headers=headers,
        model="github_copilot/claude-opus-4",
        litellm_params=GenericLiteLLMParams()
    )

    # Verify that original headers are preserved
    assert updated_headers["editor-version"] == "vscode/1.104.2"
    assert updated_headers["user-agent"] == "GitHubCopilotChat/0.31.3"
    assert updated_headers["editor-plugin-version"] == "copilot-chat/0.31.3"
    assert updated_headers["Copilot-Integration-Id"] == "vscode-chat"

    # Verify that auth headers are added
    assert "Authorization" in updated_headers
    assert updated_headers["Authorization"] == "Bearer gh.test-key"

    # Verify X-Initiator is added
    assert updated_headers["X-Initiator"] == "user"


def test_github_copilot_responses_api_extra_headers_x_initiator_override():
    """Test that X-Initiator can be overridden via extra_headers."""
    config = GithubCopilotResponsesAPIConfig()

    # Mock authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key"

    # Pre-populate headers with X-Initiator override
    headers = {
        "X-Initiator": "agent",  # Override the default
        "editor-version": "vscode/1.104.2"
    }

    # Call validate_environment
    updated_headers = config.validate_environment(
        headers=headers,
        model="github_copilot/claude-opus-4",
        litellm_params=GenericLiteLLMParams()
    )

    # Verify X-Initiator was not overridden (preserved user's value)
    assert updated_headers["X-Initiator"] == "agent"

    # Verify other headers are still there
    assert updated_headers["editor-version"] == "vscode/1.104.2"
    assert updated_headers["Authorization"] == "Bearer gh.test-key"