"""Advisory first-contender timing; election guards remain the sole authority."""
import hashlib

from mesh.wire import cbor


def contender_delay(run_id,domain,service,peers,peer):
    """Spread independent services across verified initial voters, within 2s.

    This is only a startup ordering hint. An absent preferred voter delays
    backups by at most two seconds; no candidate is excluded, selected as a
    leader, or excused from any original role, source, lease or CAS check.
    """
    peers=tuple(sorted(set(peers)))
    if peer not in peers or len(peers)<2:return 0.
    def rank(candidate):
        return hashlib.sha256(cbor.encode(dict(run_id=run_id,domain=domain,
            service=service,peer_id=candidate))).digest(),candidate
    ordered=sorted(peers,key=rank)
    return 2.*ordered.index(peer)/(len(ordered)-1)


def await_contender(election,stop):
    """Wait once, before the first acquire/nonce dispatch; cancellation wins."""
    return not stop.wait(getattr(election,'startup_delay_s',0.))


def spread_contenders(run_id,elections,peers,peer):
    """Assign balanced first-turn hints once the complete inventory is known.

    Independent per-service hashes can concentrate most actors on one voter.
    Hash-order the inventory and voters, then rotate preferences evenly. All
    backups still start within the same two seconds and run the original CAS.
    No leader, candidate eligibility or service lease is assigned here.
    """
    peers=tuple(sorted(set(peers)))
    if peer not in peers or len(peers)<2:
        for election in elections.values():election.startup_delay_s=0.
        return
    def digest(value):return hashlib.sha256(cbor.encode(dict(run_id=run_id,value=value))).digest()
    voters=sorted(peers,key=lambda candidate:(digest(candidate),candidate))
    keys=sorted(elections,key=lambda key:(digest(list(key)),key))
    for index,key in enumerate(keys):
        rank=(voters.index(peer)-index)%len(voters)
        elections[key].startup_delay_s=2.*rank/(len(voters)-1)
