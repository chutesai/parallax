"""Original target proof signing after the complete departure validation."""
import time

from mesh.runtime import cpu_departure as P
from mesh.runtime.committed_reads import ReadBudget, require
from mesh.wire import envelope
from mesh.wire.status import DynStatus as D


def sign_proof(cut,body,seed,*,deadline,cancel):
    encoded=P.PROOF.encode(body)
    request=P.verify_request(body['request'],cut._run)
    budget=ReadBudget(min(deadline,cut.budget.deadline),cancel)
    cut._participant_fences();cut._check_current()
    budget.check()
    require(body['observed_unix_ms'] < body['original_deadline_unix_ms']
        == request['original_deadline_unix_ms']
        and time.time_ns()//1_000_000 < body['original_deadline_unix_ms'],D.REFUSED_DEADLINE)
    return envelope.sign('cpu-departure-proof',encoded,seed)
