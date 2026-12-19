"""Evidence schema and verdicts. A crafted record is not a hardware run."""

from ops.qual.dyn_hardware.shape import SMOKE_TRAINERS


def mixed_current_cut(cut, *, participant_id, incarnation, launch_generation,
                      class_id, package_digest, run_object_sha256):
    """Read original signed membership through the real accepted-floor consumer.

    Returns original bytes for inspection. It deliberately does not turn Join,
    heartbeat, completed input tokens or local counters into accepted training.
    """
    from mesh.participant.session import HeadKeeper
    from mesh.runtime.committed_reads import CommittedReadCut
    from mesh.wire import ids
    from .binding import require

    require(type(cut) is CommittedReadCut and type(cut.keeper) is HeadKeeper,
            'original live accepted-cut consumer required')
    cut._check_current()
    require(cut._run['v'] == 2 and cut._run['execution_profile'] == 'production' and
            cut._run['rank_count'] == 1, 'production rank-one accepted cut required')
    raw_run = cut.blob(cut._head['run_object_cid'])
    require(ids.sha256(raw_run) == run_object_sha256, 'original run bytes differ')
    require((cut.participant_id, cut.incarnation) == (participant_id, incarnation), 'observer identity differs')
    row = cut.current_participant(participant_id)
    member = row.value
    require((member['participant_id'], member['incarnation'], member['launch_generation'],
             member['capacity_class'], member['package_digest'], member['status']) ==
            (participant_id, incarnation, launch_generation, class_id, package_digest, 'live'),
            'accepted original member/class/package/generation differs')
    cut.session(participant_id, incarnation)
    with cut.keeper._lock:
        cut._check_current()
        signed_head = cut.keeper.current().head_env
        require(ids.cid(signed_head) == cut.head_cid, 'accepted head changed during export')
        return dict(head_cid=cut.head_cid, member_raw=row.raw,
                    signed_head=signed_head, run_object=raw_run,
                    accepted_training_proven=False)


class MixedOutcomeWatchdog:
    """Nonrenewable outer deadlines, independent of protocol authorization.

    The caller supplies original verifier results, not status-file counters.
    A timeline never verifies those results or authorizes a head. All per-node
    launch times must be captured by the launcher, never inferred at observe.
    """
    def __init__(self, launches, *, first_work_timeout_s=2700, completion_timeout_s=5400):
        import math
        from .binding import require
        require(type(launches) is dict and set(launches) == {'spark-0', 'spark-1', 'mac'},
                'three original supervisor launch times required')
        require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in launches.values()),
                'finite monotonic launch times required')
        require(max(launches.values()) - min(launches.values()) <= 60, 'participant launch window exceeded')
        require(type(first_work_timeout_s) is int and 0 < first_work_timeout_s <= 2700 and
                type(completion_timeout_s) is int and 0 < completion_timeout_s <= 5400,
                'outer timeouts may not be extended')
        self.launches = dict(launches)
        self.first_work_timeout_s, self.completion_timeout_s = first_work_timeout_s, completion_timeout_s
        self.first = {node: None for node in launches}
        self.updates = {node: set() for node in launches}
        self.seen = set()
        self.last = min(launches.values())

    def account(self, node, update_identity, *, now):
        """Accounting only, called AFTER the independent causal verifier.

        It cannot accept a whole observation JSON or infer acceptance from a
        counter. Duplicate identities are refused globally across all nodes.
        """
        import math
        from .binding import require
        require(node in self.launches and type(now) in (int, float) and math.isfinite(now)
                and now >= self.launches[node], 'update predates its supervisor launch')
        require(type(update_identity) is bytes and len(update_identity) == 32,
                'original contribution identity required')
        self.check(now=now)
        require(update_identity not in self.seen, 'replayed/double-credited contribution')
        require(len(self.updates[node]) < 3, 'unaccounted extra optimizer update')
        self.seen.add(update_identity)
        self.updates[node].add(update_identity)
        if self.first[node] is None:
            self.first[node] = now

    def check(self, *, now):
        import math
        from .binding import require
        require(type(now) in (int, float) and math.isfinite(now) and now >= self.last,
                'monotonic watchdog clock regressed')
        self.last = now
        for node, launched in self.launches.items():
            require(self.first[node] is not None or now < launched + self.first_work_timeout_s,
                    'first accepted work deadline: ' + node)
        require(self.accounted_complete or now < min(self.launches.values()) + self.completion_timeout_s,
                'nine accepted updates deadline exceeded')

    @property
    def accounted_complete(self):
        return all(len(updates) == 3 for updates in self.updates.values())

_HEX = frozenset("0123456789abcdef")
_STUDY_VERDICTS = frozenset({"PASS", "FAIL", "INCOMPLETE"})
_PHASE_VERDICTS = frozenset({"pass", "fail", "incomplete"})


def value_ok(kind: str, value) -> bool:
    if kind in ("bytes", "uint"):
        return type(value) is int and 0 < value < 2**64
    if kind == "true":
        return value is True
    if kind == "false":
        return value is False
    if kind == "bool":
        return type(value) is bool
    if kind == "digest":
        return isinstance(value, str) and len(value) == 64 and all(ch in _HEX for ch in value)
    if kind == "nonempty":
        return isinstance(value, str) and bool(value) and value == value.strip() and value != "UNSEALED"
    if kind == "object":
        return isinstance(value, dict) and len(value) > 0
    if kind == "decimal":
        if not isinstance(value, str) or value == "UNSEALED":
            return False
        body = value[1:] if value.startswith("-") else value
        if not body or body.count(".") > 1:
            return False
        return all(part.isdigit() and part for part in body.split("."))
    if kind.startswith("enum:"):
        return isinstance(value, str) and value in kind.split(":", 1)[1].split("|")
    return False


def assess_phase(phase, record) -> str:
    if not isinstance(record, dict):
        return "incomplete"
    claimed = record.get("verdict")
    if claimed is not None and claimed not in _PHASE_VERDICTS:
        return "fail"
    missing = False
    for key, kind in phase.requires:
        value = record.get(key, "UNSEALED")
        if value == "UNSEALED" or value is None:
            missing = True
            continue
        if not value_ok(kind, value):
            return "fail"
    if missing:
        return "fail" if claimed == "pass" else "incomplete"
    if phase.check is not None:
        checked = phase.check(record)
        if checked not in _PHASE_VERDICTS:
            return "fail"
        if checked != "pass":
            return checked
    if claimed == "fail":
        return "fail"
    if claimed not in (None, "pass"):
        return "incomplete"
    return "pass"


def _fail_if_claimed_pass(document, assessed: str) -> str:
    """Keep an explicit FAIL or INCOMPLETE. PASS is derived, never promoted."""
    claimed = document.get("verdict")
    if claimed == "FAIL":
        return "FAIL"
    if claimed == "INCOMPLETE" and assessed == "PASS":
        return "INCOMPLETE"
    if claimed == "PASS" and assessed != "PASS":
        return "FAIL"
    return assessed


def assess(study, document) -> str:
    """Return PASS only for a complete hardware evidence record of this study."""
    if not isinstance(document, dict):
        return "FAIL"
    if document.get("verdict") not in _STUDY_VERDICTS | {None}:
        return "FAIL"
    if document.get("host_label") != "hardware":
        return _fail_if_claimed_pass(document, "FAIL" if document.get("verdict") == "PASS" else "INCOMPLETE")
    if document.get("schema") != "dyn-hardware-evidence-v1":
        return "FAIL"
    if document.get("study") != study.id or document.get("evidence_label") != study.evidence_label:
        return "FAIL"
    if document.get("shape") != "fine3_f7168_k10":
        return "FAIL"
    if document.get("owner_eligibility_defaulted") is not False:
        return "FAIL"
    if document.get("tolerance_authorizes_head") is not False:
        return "FAIL"
    if document.get("cross_class_bit_equality") is not False:
        return "FAIL"
    if document.get("seal_verified") is not True or document.get("limits_status") != "SEALED":
        return _fail_if_claimed_pass(document, "INCOMPLETE")
    if document.get("cleanup_ok") is not True:
        return "FAIL"
    if document.get("owner_trust_satisfied") is not True:
        return _fail_if_claimed_pass(document, "INCOMPLETE")
    if document.get("owner_trust_mode") not in ("trusted-policy", "verified-untrusted"):
        return "FAIL"
    if document.get("owner_eligibility") is True and document.get("owner_eligibility_source") != "sealed-capability":
        return "FAIL"
    if study.trainer_policy == "larger-than-smoke":
        count = document.get("trainer_nodes")
        minimum = document.get("sealed_min_trainers")
        if type(count) is not int or type(minimum) is not int:
            return _fail_if_claimed_pass(document, "INCOMPLETE")
        if count <= SMOKE_TRAINERS or count < minimum:
            return "FAIL"
    identities = (
        "raw_tensor_id", "canonical_tensor_id", "owner_state_digest",
        "moments_digest", "router_digest", "intake_digest", "source_sha256",
        "run_object_sha256",
    )
    for key in identities:
        if not value_ok("digest", document.get(key)):
            return _fail_if_claimed_pass(document, "INCOMPLETE")
    packages = document.get("package_sha256")
    if not isinstance(packages, dict) or not packages:
        return _fail_if_claimed_pass(document, "INCOMPLETE")
    if any(not value_ok("digest", value) for value in packages.values()):
        return "FAIL"
    phases = document.get("phases")
    if not isinstance(phases, dict):
        return "FAIL"
    states = []
    for phase in study.phases:
        states.append(assess_phase(phase, phases.get(phase.id)))
    if any(state == "fail" for state in states):
        return "FAIL"
    if any(state != "pass" for state in states) or len(states) != len(study.phases):
        return _fail_if_claimed_pass(document, "INCOMPLETE")
    return _fail_if_claimed_pass(document, "PASS")
