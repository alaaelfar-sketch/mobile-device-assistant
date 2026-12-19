import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from app.prompts.templates import SYSTEM_PROMPT, build_retry_prompt, build_user_prompt
from app.schema.device import Device

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

# base_url is optional, i use it so i can work with groq (openai compatible api)
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)

MAX_RETRIES = 2


def extract_device(text: str) -> Device:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(text)},
    ]

    last_error = None

    for attempt in range(MAX_RETRIES):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        content = response.choices[0].message.content
        print(f"attempt {attempt + 1}:", content)  # for debugging

        try:
            data = json.loads(content)
            device = Device.model_validate(data)
            return device
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = str(e)
            # send the bad answer + the error back to the model so it can fix it
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": build_retry_prompt(last_error)})

    raise ValueError(f"Extraction failed after retries: {last_error}")
