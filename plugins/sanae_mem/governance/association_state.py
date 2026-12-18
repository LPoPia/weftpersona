from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class AssociationHookRequest:
    session_id: str
    binding_session_id: str
    query: str


class AssociationState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._hot_running = False
        self.revision = 0
        self._hook_request: AssociationHookRequest | None = None
        self._last_recall: dict | None = None
        self._delivered_hook: tuple[str, str] | None = None

    def request_current(
        self, revision: int, hook_request: AssociationHookRequest | None
    ) -> bool:
        with self.lock:
            return revision == self.revision and (
                hook_request is None or self._hook_request is hook_request
            )

    def try_start_hot(
        self, revision: int, hook_request: AssociationHookRequest | None
    ) -> bool:
        with self.lock:
            if self._hot_running or not self.request_current(revision, hook_request):
                return False
            self._hot_running = True
            return True

    def finish_hot_worker(self) -> None:
        with self.lock:
            self._hot_running = False

    def switch_session(self) -> None:
        with self.lock:
            self.revision += 1
            self._last_recall = None
            self._delivered_hook = None
            self._hook_request = None

    def hook_active(
        self,
        request: AssociationHookRequest,
        *,
        binding_session_id: str | None = None,
    ) -> bool:
        with self.lock:
            return self._hook_request is request and (
                binding_session_id is None
                or request.binding_session_id == binding_session_id
            )

    def begin_hook_recall(
        self,
        session_id: str,
        binding_session_id: str,
        query: str,
    ) -> AssociationHookRequest:
        with self.lock:
            request = AssociationHookRequest(session_id, binding_session_id, query)
            self._hook_request = request
            return request

    def store_recall(
        self,
        result: dict,
        revision: int,
        hook_request: AssociationHookRequest | None,
    ) -> bool:
        with self.lock:
            current = self.request_current(revision, hook_request)
            if current:
                self._last_recall = result
                self._delivered_hook = None
            return current

    def mark_hook_delivered(
        self,
        request: AssociationHookRequest,
        result: dict,
        *,
        binding_session_id: str | None = None,
        on_deliver: Callable[[], None] | None = None,
    ) -> bool:
        with self.lock:
            if not self.hook_active(request, binding_session_id=binding_session_id):
                return False
            if self._last_recall is result:
                self._delivered_hook = (request.session_id, request.query)
            if on_deliver is not None:
                on_deliver()
            return True

    def hook_takes_prefetch(self, query: str, session_id: str, public: bool) -> bool:
        if public:
            return False
        with self.lock:
            key = (session_id, query)
            pending, self._hook_request = self._hook_request, None
            return (
                pending is not None and (pending.session_id, pending.query) == key
            ) or self._delivered_hook == key

    def current_recall_event_ids(self) -> tuple[int, ...]:
        state = self.current_recall()
        return state["event_ids"] if state is not None else ()

    def current_recall(self) -> dict | None:
        with self.lock:
            return self._last_recall


def recalled_event_ids(items: Sequence[Mapping[str, object]]) -> tuple[int, ...]:
    return tuple(
        dict.fromkeys(
            event_id
            for item in items
            if type(event_id := item.get("id")) is int
            and event_id > 0
            and item.get("source_table", "event") == "event"
            and item.get("attribution") != "shared_experience"
            and not item.get("shared")
        )
    )
