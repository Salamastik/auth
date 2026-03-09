from fastapi import HTTPException
from typing import Literal, Optional
import logging
from litellm.proxy._types import UserAPIKeyAuth
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger

logger = logging.getLogger("litellm-proxy")


class ClaudeClientEnforcer(CustomLogger):

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: Literal[
            "completion",
            "text_completion",
            "embeddings",
            "image_generation",
            "moderation",
            "audio_transcription",
            "anthropic_messages",
        ],
    ):

        api_key_tags = getattr(user_api_key_dict, "tags", []) or []

        is_claude_client = call_type == "anthropic_messages"
        has_claude_tag = "CLAUDE" in api_key_tags

        # אם הבקשה היא מ-Claude CLI אבל אין תג CLAUDE
        if is_claude_client and not has_claude_tag:
            logger.warning("Claude client requires CLAUDE tag, but tag is missing.")
            raise HTTPException(status_code=403, detail="Claude client requires API key with CLAUDE tag")
        
        # אם המפתח הוא עם תג CLAUDE אבל הבקשה לא מגיעה מ-Claude
        if has_claude_tag and not is_claude_client:
            logger.warning("API key with CLAUDE tag may only be used by CLAUDE client.")
            raise HTTPException(status_code=403, detail="API key with CLAUDE tag may only be used by CLAUDE client")

        logger.debug("Request passed Claude client enforcement")

        return data


# יצירת מופע של ה-class כדי להשתמש בו בהגדרות LiteLLM
proxy_handler_instance = ClaudeClientEnforcer()
