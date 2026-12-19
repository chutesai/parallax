"""Wave 0 scale-simulator scaffold (package S).

Hundreds to thousands of simulated trainers run as asyncio tasks against the
stub relay. Stage 1 points the same worker at real discovery, Join, and
liveness. ``--synthetic-payload-bytes`` is reserved for AT-35 and is not sent
by the stub.
"""
