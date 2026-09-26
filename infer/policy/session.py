"""Thread-safe episode/session state for policy inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from time import time
from typing import Any, Dict, Optional


@dataclass
class EpisodeState:
    demo_encoded: bool = False
    demo_id: Optional[str] = None
    demo_path: Optional[str] = None
    z_intent: Any = None
    demo_payload: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    encoded_at: Optional[float] = None


class SessionStore:
    def __init__(self) -> None:
        self._lock = RLock()
        self._state = EpisodeState()

    def get(self) -> EpisodeState:
        with self._lock:
            return self._state

    def set_demo(
        self,
        *,
        demo_id: str,
        demo_path: Optional[str],
        z_intent: Any = None,
        demo_payload: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EpisodeState:
        with self._lock:
            self._state = EpisodeState(
                demo_encoded=True,
                demo_id=demo_id,
                demo_path=demo_path,
                z_intent=z_intent,
                demo_payload=demo_payload,
                metadata=dict(metadata or {}),
                encoded_at=time(),
            )
            return self._state

    def reset(self) -> EpisodeState:
        with self._lock:
            self._state = EpisodeState()
            return self._state
