"""Qualification ladder tooling (docs/ops/QUALIFICATION_LADDER_20260907.md).

ops/qual/local_transport.py  the start-line coordinator's ssh payloads executed
                             on THIS host (the CPU soak's transport)
ops/qual/soak_fleet.py       rung 1: the CPU multi-service soak (real relays,
                             real coordinator, real trainer script on gloo)
ops/qual/canary_drill.sh     rung 2: the GPU canary drill (commands only)
ops/qual/canary_plan.md      rung 2: the evidence each drill step must show
"""
