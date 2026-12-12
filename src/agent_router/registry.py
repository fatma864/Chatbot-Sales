
"""
Registry for the modular Agent Router.

Responsibilities:
- Register handlers under unique route names.
- Retrieve a handler by route name.
- Expose registered route names for validation and testing.
"""

from __future__ import annotations

from threading import RLock

from src.agent_router.contracts import Handler


class HandlerNotFoundError(LookupError):
    """Raised when a requested route has no registered handler."""


class DuplicateHandlerError(ValueError):
    """Raised when a route name is already registered."""


class HandlerRegistry:
    """
    Stores the relationship between route names and handlers.

    The registry does not choose routes or execute handlers.
    Those responsibilities belong to policies.py and router.py.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, Handler] = {}
        self._lock = RLock()

    def register(
        self,
        route_name: str,
        handler: Handler,
    ) -> None:
        """Register a handler under a unique route name."""

        if not isinstance(route_name, str) or not route_name.strip():
            raise ValueError("route_name must be a non-empty string.")

        if not callable(getattr(handler, "handle", None)):
            raise TypeError(
                "handler must implement a callable handle(request) method."
            )

        route_name = route_name.strip()

        with self._lock:
            if route_name in self._handlers:
                raise DuplicateHandlerError(
                    f"Handler already registered for route: {route_name}"
                )

            self._handlers[route_name] = handler

    def get(self, route_name: str) -> Handler:
        """Return the handler registered for a route."""

        with self._lock:
            handler = self._handlers.get(route_name)

        if handler is None:
            raise HandlerNotFoundError(
                f"No handler registered for route: {route_name}"
            )

        return handler

    def has(self, route_name: str) -> bool:
        """Check whether a route has a registered handler."""

        with self._lock:
            return route_name in self._handlers

    def list_routes(self) -> tuple[str, ...]:
        """Return the registered route names."""

        with self._lock:
            return tuple(self._handlers.keys())

    def unregister(self, route_name: str) -> bool:
        """
        Remove a registered handler.

        Returns True if a handler was removed, otherwise False.
        """

        with self._lock:
            return self._handlers.pop(route_name, None) is not None

    def __len__(self) -> int:
        """Return the number of registered handlers."""

        with self._lock:
            return len(self._handlers)