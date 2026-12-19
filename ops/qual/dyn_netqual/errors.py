"""Planner rejections. None of these is a T06 PASS."""


class PlanRejection(Exception):
    """A request that must not be turned into a T06 PASS.

    ``code`` is ``malformed``, ``unsupported``, ``stale``, ``absent``, or ``refused``.
    """

    def __init__(self, code: str, message: str):
        if code not in ("malformed", "unsupported", "stale", "absent", "refused"):
            raise ValueError(code)
        self.code = code
        super().__init__(message)
