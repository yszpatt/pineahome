"""Thread-safe publish/subscribe event bus for decoupling UI, HA, Vision, and Voice."""
from dataclasses import dataclass, field
import logging
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    topic: str
    payload: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


EventHandler = Callable[[Event], None]


class EventBus:
    """In-process pub/sub bus with wildcard '*' support and isolated handler errors."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[EventHandler]] = {}

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        with self._lock:
            handlers = self._subscribers.setdefault(topic, [])
            if handler not in handlers:
                handlers.append(handler)

    def unsubscribe(self, topic: str, handler: EventHandler) -> None:
        with self._lock:
            handlers = self._subscribers.get(topic)
            if not handlers:
                return
            if handler in handlers:
                handlers.remove(handler)
            if not handlers:
                self._subscribers.pop(topic, None)

    def publish(self, topic: str, payload: dict[str, Any] | None = None) -> Event:
        event = Event(topic=topic, payload=dict(payload or {}))
        with self._lock:
            targets = list(self._subscribers.get(topic, ()))
            if topic != "*":
                targets.extend(self._subscribers.get("*", ()))

        for handler in targets:
            try:
                handler(event)
            except Exception:
                logger.exception("Event handler failed for topic %s", topic)
        return event
