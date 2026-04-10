from __future__ import annotations

from datetime import datetime

from models import Event


class Watcher:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.snapshots: list[dict[str, float]] = []

    def record(self, tick: int, actor: str, message: str) -> None:
        self.events.append(
            Event(
                timestamp=datetime.utcnow().isoformat(timespec="seconds") + "Z",
                tick=tick,
                actor=actor,
                message=message,
            )
        )

    def snapshot(self, metrics: dict[str, float]) -> None:
        self.snapshots.append(dict(metrics))

    def recent_event_lines(self, max_items: int = 20) -> list[str]:
        return [f"[t={event.tick}] {event.actor}: {event.message}" for event in self.events[-max_items:]]
