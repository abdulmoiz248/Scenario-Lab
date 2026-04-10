from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import TypeVar

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel

from env_loader import load_environment

T = TypeVar("T", bound=BaseModel)


@dataclass
class GroqKeyPool:
    keys: list[str]
    _index: int = 0

    @classmethod
    def from_environment(cls) -> "GroqKeyPool":
        load_environment()

        keys: list[str] = []
        comma_keys = os.getenv("GROQ_API_KEYS", "")
        if comma_keys.strip():
            keys.extend([item.strip() for item in comma_keys.split(",") if item.strip()])

        for suffix in ("1", "2", "3"):
            value = os.getenv(f"GROQ_API_KEY_{suffix}", "").strip()
            if value:
                keys.append(value)

        single_key = os.getenv("GROQ_API_KEY", "").strip()
        if single_key:
            keys.append(single_key)

        unique_keys = list(dict.fromkeys(keys))
        return cls(keys=unique_keys)

    def has_keys(self) -> bool:
        return bool(self.keys)


class GroqLLMRuntime:
    def __init__(self, model: str, api_key: str, temperature: float = 0.2) -> None:
        self.model = model
        self.api_key = api_key
        self.llm = ChatGroq(model=model, temperature=temperature, api_key=api_key)

    async def structured_invoke(self, prompt: str, schema: type[T]) -> T:
        parser = PydanticOutputParser(pydantic_object=schema)
        template = PromptTemplate(
            template=(
                "You are a careful simulation engine.\n"
                "Return strictly valid JSON matching the schema instructions.\n"
                "{format_instructions}\n\n"
                "Task:\n{task_prompt}"
            ),
            input_variables=["task_prompt"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        chain = template | self.llm | parser
        return await chain.ainvoke({"task_prompt": prompt})


class GroqRuntimeRouter:
    def __init__(
        self,
        model: str,
        key_pool: GroqKeyPool,
        temperature: float = 0.2,
        preferred_key: str | None = None,
    ) -> None:
        self.model = model
        self.key_pool = key_pool
        self.temperature = temperature
        self.preferred_key = preferred_key

    async def structured_invoke(self, prompt: str, schema: type[T], label: str = "task") -> T:
        if not self.key_pool.has_keys():
            raise RuntimeError(
                "No Groq API keys found. Set GROQ_API_KEY, GROQ_API_KEY_1/2/3, or GROQ_API_KEYS in .env."
            )

        candidate_keys: list[str] = []
        if self.preferred_key:
            candidate_keys.append(self.preferred_key)
        for key in self.key_pool.keys:
            if key not in candidate_keys:
                candidate_keys.append(key)

        last_error: Exception | None = None
        for attempt, api_key in enumerate(candidate_keys, start=1):
            key_slot = candidate_keys.index(api_key) + 1
            print(f"[groq:{label}] attempt={attempt} key_slot={key_slot}", flush=True)
            runtime = GroqLLMRuntime(model=self.model, api_key=api_key, temperature=self.temperature)
            try:
                return await runtime.structured_invoke(prompt, schema)
            except Exception as exc:
                last_error = exc
                message = str(exc).lower()
                if "rate limit" in message or "429" in message or "retry" in message:
                    print(f"[groq:{label}] rate-limited on key_slot={key_slot}; rotating key", flush=True)
                    await asyncio.sleep(0.4)
                    continue
                raise

        if last_error is not None:
            raise last_error
        raise RuntimeError("Groq request failed without a captured exception.")
