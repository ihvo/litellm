"""
GitHub Copilot Responses API transformation handler.

Handles transformation of Responses API requests and responses for GitHub Copilot,
reusing the existing authenticator for API key management.
"""
from typing import Any, Dict, Optional, Tuple, List, Union
import httpx

from litellm.exceptions import AuthenticationError
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm._logging import verbose_logger

from ..authenticator import Authenticator
from ..common_utils import GetAPIKeyError


class GithubCopilotResponsesAPIConfig(OpenAIResponsesAPIConfig):
    """
    Configuration for GitHub Copilot Responses API.

    Inherits from OpenAIResponsesAPIConfig to leverage OpenAI-compatible
    response handling while adding GitHub Copilot specific authentication
    and header management.
    """

    GITHUB_COPILOT_API_BASE = "https://api.githubcopilot.com/"

    def __init__(self):
        super().__init__()
        self.authenticator = Authenticator()

    @property
    def custom_llm_provider(self) -> LlmProviders:
        """Return the provider identifier for GitHub Copilot."""
        return LlmProviders.GITHUB_COPILOT

    def validate_environment(
        self, headers: dict, model: str, litellm_params: Optional[GenericLiteLLMParams]
    ) -> dict:
        """
        Validate and set up the environment for GitHub Copilot Responses API.

        Uses the existing authenticator to get dynamic API keys and adds
        GitHub Copilot specific headers.

        Args:
            headers: Request headers to update
            model: Model name being used
            litellm_params: Additional parameters from litellm

        Returns:
            Updated headers dictionary with authentication

        Raises:
            AuthenticationError: If API key retrieval fails
        """
        # Get dynamic API key using existing authenticator
        try:
            dynamic_api_key = self.authenticator.get_api_key()
        except GetAPIKeyError as e:
            raise AuthenticationError(
                model=model,
                llm_provider="github_copilot",
                message=str(e),
            )

        # Update headers with authentication
        headers.update({
            "Authorization": f"Bearer {dynamic_api_key}",
        })

        # Add X-Initiator header if not already set
        # Default to "user" unless we detect agent-initiated patterns
        if "X-Initiator" not in headers:
            headers["X-Initiator"] = "user"  # Will be enhanced with input analysis

        # Add Copilot-Vision-Request header if input contains images
        # This will be set in transform_responses_api_request when we have access to input

        verbose_logger.debug(
            f"GitHub Copilot Responses API headers set for model: {model}"
        )

        return headers

    def get_complete_url(
        self,
        api_base: Optional[str],
        litellm_params: dict,
    ) -> str:
        """
        Get the complete URL for GitHub Copilot Responses API endpoint.

        Uses the authenticator to get dynamic base URL if available,
        otherwise falls back to the default GitHub Copilot API base.

        Args:
            api_base: Optional API base URL override
            litellm_params: Additional parameters from litellm

        Returns:
            Complete URL for the responses endpoint
        """
        # Use authenticator for dynamic base URL or fallback to default
        if api_base is None:
            api_base = self.authenticator.get_api_base() or self.GITHUB_COPILOT_API_BASE

        # Ensure no trailing slash
        api_base = api_base.rstrip("/")

        return f"{api_base}/responses"

    def get_supported_openai_params(self, model: str) -> list:
        """
        Get the list of supported OpenAI parameters for GitHub Copilot.

        Inherits from parent class and adds any GitHub Copilot specific
        parameter support.

        Args:
            model: Model name to check parameters for

        Returns:
            List of supported parameter names
        """
        # Get base parameters from OpenAI
        base_params = super().get_supported_openai_params(model)

        # GitHub Copilot supports the same parameters as OpenAI
        # Could add GitHub Copilot specific params here if needed

        return base_params

    def transform_responses_api_request(
        self,
        model: str,
        input: Union[str, Any],
        response_api_optional_request_params: Dict,
        litellm_params: GenericLiteLLMParams,
        headers: dict,
    ) -> Dict:
        """
        Transform the Responses API request for GitHub Copilot.

        Analyzes the input to set appropriate headers and calls parent
        class for standard transformation.

        Args:
            model: Model name
            input: Input data (string or structured input)
            response_api_optional_request_params: Optional parameters
            litellm_params: LiteLLM parameters
            headers: Request headers to update

        Returns:
            Transformed request parameters
        """
        # Analyze input to determine initiator (only if not already set)
        if "X-Initiator" not in headers:
            initiator = self._determine_initiator_from_input(input)
            headers["X-Initiator"] = initiator

        # Check for vision content (only if not already set)
        if "Copilot-Vision-Request" not in headers and self._has_vision_content_in_input(input):
            headers["Copilot-Vision-Request"] = "true"
            verbose_logger.debug("Vision content detected, adding Copilot-Vision-Request header")

        # Call parent class for standard transformation
        return super().transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
        )

    def _determine_initiator_from_input(self, input: Union[str, Any]) -> str:
        """
        Determine if request is user or agent initiated based on input.

        Analyzes input content to determine if the request appears to be
        from an agent (assistant/tool) or user.

        Args:
            input: The input data to analyze

        Returns:
            "agent" if agent-initiated patterns detected, "user" otherwise
        """
        # If input is a list, check for agent patterns
        if isinstance(input, list):
            for item in input:
                if isinstance(item, dict):
                    # Check for role field indicating agent/assistant
                    role = item.get("role")
                    if role in ["assistant", "tool"]:
                        return "agent"
                    # Check for type field that might indicate agent
                    item_type = item.get("type")
                    if item_type in ["tool_call", "function_call"]:
                        return "agent"

        # Default to user-initiated
        return "user"

    def _has_vision_content_in_input(self, input: Union[str, Any]) -> bool:
        """
        Check if input contains vision content (images).

        Args:
            input: The input data to check

        Returns:
            True if vision content detected, False otherwise
        """
        if isinstance(input, list):
            for item in input:
                if isinstance(item, dict):
                    # Check for image_url field
                    if "image_url" in item:
                        return True
                    # Check for type indicating image
                    if item.get("type") == "image_url":
                        return True
                    # Check nested content for images
                    content = item.get("content")
                    if isinstance(content, list):
                        for content_item in content:
                            if isinstance(content_item, dict):
                                if "image_url" in content_item or content_item.get("type") == "image_url":
                                    return True
        return False