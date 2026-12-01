
import json
import logging

from headlineguard.agent.prompts import EXTRACTION_SYSTEM_PROMPT
from headlineguard.config import Settings, get_settings
from headlineguard.llm import LLMClient
from headlineguard.models import Extraction, Headline


logger = logging.getLogger(__name__)


def extract(
    headline: Headline,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
) -> Extraction:
    """Extract structured information from a news headline."""

    settings = settings or get_settings()
    llm = llm or LLMClient(settings=settings)

    input_data = {
        "headline": headline.title,
    }

    if headline.summary:
        input_data["summary"] = headline.summary

    user_message = (
        "Analyze the following untrusted news data:\n"
        + json.dumps(input_data, ensure_ascii=False)
    )

    logger.debug(
        "Extracting information from headline %s",
        headline.id,
    )

    result = llm.json_call(
        model=settings.agent_model,
        system=EXTRACTION_SYSTEM_PROMPT,
        user=user_message,
        schema=Extraction,
    )

    logger.debug(
        "Extraction completed for headline %s",
        headline.id,
    )

    return result
