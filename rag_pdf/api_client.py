"""Small synchronous HTTP client for Streamlit -> FastAPI communication.

The Streamlit UI should call this client rather than importing RAG, Chroma,
ingestion, or Groq modules. Keep one instance in st.session_state.
"""
from __future__ import annotations

from typing import Any
import httpx


class AssistantAPIError(RuntimeError):
    pass


class AssistantAPIClient:
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = dict(kwargs.pop("headers", {}))
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            response = httpx.request(
                method, f"{self.base_url}{path}", headers=headers,
                timeout=self.timeout, **kwargs,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json().get("detail", exc.response.text)
            except ValueError:
                detail = exc.response.text
            raise AssistantAPIError(f"API returned {exc.response.status_code}: {detail}") from exc
        except httpx.HTTPError as exc:
            raise AssistantAPIError(f"Could not reach the assistant API: {exc}") from exc
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def register(self, email: str, password: str) -> dict:
        result = self._request("POST", "/auth/register", json={"email": email, "password": password})
        self.token = result["access_token"]
        return result

    def login(self, email: str, password: str) -> dict:
        result = self._request("POST", "/auth/token", data={"username": email, "password": password})
        self.token = result["access_token"]
        return result

    def me(self) -> dict:
        return self._request("GET", "/users/me")

    def conversations(self) -> list[dict]:
        return self._request("GET", "/conversations")

    def create_conversation(self, title: str = "New conversation") -> dict:
        return self._request("POST", "/conversations", json={"title": title})

    def messages(self, conversation_id: str) -> dict:
        return self._request("GET", f"/conversations/{conversation_id}/messages")

    def clear_messages(self, conversation_id: str) -> dict:
        return self._request("DELETE", f"/conversations/{conversation_id}/messages")

    def chat(self, question: str, conversation_id: str | None = None) -> dict:
        return self._request(
            "POST", "/chat",
            json={"question": question, "conversation_id": conversation_id},
        )

    def documents(self) -> list[dict]:
        return self._request("GET", "/documents")

    def upload_document(self, filename: str, content: bytes) -> dict:
        return self._request(
            "POST", "/documents",
            files={"file": (filename, content)},
        )

    def delete_document(self, document_id: str) -> dict:
        return self._request("DELETE", f"/documents/{document_id}")

    def logout(self) -> None:
        self.token = None
