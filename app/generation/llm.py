import os

from google import genai
from google.genai import types

from app.generation.prompts import SYSTEM_PROMPT


class LLM:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is not configured")

        self.model_name = os.environ["GEMINI_MODEL"]

        self.client = genai.Client(api_key=api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        max_output_tokens: int = 1024
    ) -> str:

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=max_output_tokens
            )
        )

        if not response.text:
            raise RuntimeError("LLM returned no text")

        return response.text