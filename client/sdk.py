from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from typing import Any

import httpx


class AnalystClientError(Exception):
    def __init__(self, message: str, status_code=None, request_id=None):
        self.message = message
        self.status_code = status_code
        self.request_id = request_id

        full_message = message
        if status_code is not None:
            full_message = f"HTTP {status_code}: {full_message}"
        if request_id is not None:
            full_message = f"{full_message} (request_id={request_id})"

        super().__init__(full_message)


class DocumentAnalystClient:
    RETRY_STATUS_CODES = {429, 503}

    def __init__(
        self,
        endpoint_name: str,
        host: str | None = None,
        token: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.endpoint_name = endpoint_name
        self.host = (host or os.environ.get("DATABRICKS_HOST") or "").rstrip("/")
        self.token = token or os.environ.get("DATABRICKS_TOKEN")
        self.timeout = timeout
        self.max_retries = max_retries

        if not self.endpoint_name:
            raise OSError("Missing endpoint_name.")
        if not self.host:
            raise OSError("Missing DATABRICKS_HOST.")
        if not self.token:
            raise OSError("Missing DATABRICKS_TOKEN.")

        self._client = httpx.Client(timeout=self.timeout)

    def ask(self, question: str) -> str:
        if not self.health_check():
            raise AnalystClientError(f"Endpoint {self.endpoint_name} is not READY.")

        response = self._request(
            "POST",
            self._invocations_url,
            json=self._payload(question),
        )

        return self._extract_answer(response.json())

    def ask_streaming(self, question: str) -> Iterator[str]:
        if not self.health_check():
            raise AnalystClientError(f"Endpoint {self.endpoint_name} is not READY.")

        delay = 1.0
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                with self._client.stream(
                    "POST",
                    self._invocations_url,
                    headers=self._headers(stream=True),
                    json=self._payload(question),
                    timeout=self.timeout,
                ) as response:
                    if (
                        response.status_code in self.RETRY_STATUS_CODES
                        and attempt < self.max_retries
                    ):
                        response.read()
                        time.sleep(delay)
                        delay *= 2
                        continue

                    if response.is_error:
                        response.read()
                        self._raise_response_error(response)

                    yielded = False
                    raw_lines = []

                    for line in response.iter_lines():
                        if not line:
                            continue

                        if line.startswith("data:"):
                            payload = line.removeprefix("data:").strip()
                            if payload == "[DONE]":
                                break

                            raw_lines.append(payload)
                            chunk = self._extract_stream_chunk(payload)
                            if chunk:
                                yielded = True
                                yield chunk
                        else:
                            raw_lines.append(line)

                    if not yielded:
                        answer = self._extract_answer_from_text("\n".join(raw_lines))
                        if answer:
                            yield answer

                    return

            except httpx.TimeoutException as exc:
                elapsed = time.perf_counter() - start
                raise TimeoutError(
                    f"Request timed out after {elapsed:.2f} seconds."
                ) from exc

    def health_check(self) -> bool:
        try:
            response = self._request("GET", self._status_url)
        except AnalystClientError:
            return False

        state = response.json().get("state", {})
        return state.get("ready") == "READY"

    @property
    def _status_url(self) -> str:
        return f"{self.host}/api/2.0/serving-endpoints/{self.endpoint_name}"

    @property
    def _invocations_url(self) -> str:
        return f"{self.host}/serving-endpoints/{self.endpoint_name}/invocations"

    def _headers(self, stream: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        if stream:
            headers["Accept"] = "text/event-stream"
        return headers

    def _payload(self, question: str) -> dict[str, Any]:
        return {"messages": [{"role": "user", "content": question}]}

    def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        delay = 1.0
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.request(
                    method,
                    url,
                    headers=self._headers(),
                    timeout=self.timeout,
                    **kwargs,
                )
            except httpx.TimeoutException as exc:
                elapsed = time.perf_counter() - start
                raise TimeoutError(
                    f"Request timed out after {elapsed:.2f} seconds."
                ) from exc

            if response.status_code in self.RETRY_STATUS_CODES and attempt < self.max_retries:
                time.sleep(delay)
                delay *= 2
                continue

            if response.is_error:
                self._raise_response_error(response)

            return response

        raise AnalystClientError("Request failed after retries.")

    def _raise_response_error(self, response: httpx.Response) -> None:
        request_id = self._request_id(response)
        message = response.text

        try:
            body = response.json()
        except json.JSONDecodeError:
            body = None

        if isinstance(body, dict):
            message = (
                body.get("message")
                or body.get("error")
                or body.get("error_code")
                or message
            )

        raise AnalystClientError(
            message=message,
            status_code=response.status_code,
            request_id=request_id,
        )

    def _request_id(self, response: httpx.Response) -> str | None:
        for name in (
            "x-databricks-request-id",
            "x-request-id",
            "x-databricks-response-id",
        ):
            value = response.headers.get(name)
            if value:
                return value
        return None

    def _extract_stream_chunk(self, payload: str) -> str:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return ""

        return self._extract_answer(data)

    def _extract_answer_from_text(self, text: str) -> str:
        if not text.strip():
            return ""

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return text

        return self._extract_answer(data)

    def _extract_answer(self, data: Any) -> str:
        if isinstance(data, list):
            if not data:
                return ""
            return self._extract_answer(data[0])

        if isinstance(data, dict):
            if data.get("final_answer"):
                return str(data["final_answer"])

            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                choice = choices[0]

                if isinstance(choice, dict):
                    delta = choice.get("delta")
                    if isinstance(delta, dict) and delta.get("content"):
                        return str(delta["content"])

                    message = choice.get("message")
                    if isinstance(message, dict) and message.get("content"):
                        return str(message["content"])

            messages = data.get("messages")
            if isinstance(messages, list) and messages:
                last_message = messages[-1]
                if isinstance(last_message, dict) and last_message.get("content"):
                    return str(last_message["content"])

            if "predictions" in data:
                return self._extract_answer(data["predictions"])

        return str(data)