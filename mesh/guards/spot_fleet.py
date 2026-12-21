"""The spot validator's source over a RUNNING fleet (`--backend native --backend-options <file>`).

Options (a JSON object): `work_dir` (the run's work directory on the trusted host: run object, cluster
information, genesis export, keys), `cache_dir` (where the follower keeps published versions),
`corpus_seed_file` (the corpus reader's key: mesh/guards/spot_corpus.py), `keep_versions`.

What it puts together: the replay stack built from the run's genesis export (`mesh/guards/spot_stack.py`),
the follower of the published trunk state (`spot_sources.PubFollower`, the relays' learner-facing reads,
every digest checked against the committed record), and the corpus loader (`spot_corpus.CorpusBlocks`:
the tokens a signed span names, fetched from a corpus server and verified against the signed manifest).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


def load_run(work_dir: str | Path) -> tuple[dict, dict]:
    """(run object, cluster information) of a work directory."""
    from mesh.wire import cbor, envelope

    work = Path(work_dir).resolve()
    info = json.loads((work / "cluster_info.json").read_text(encoding="utf-8"))
    run_object = cbor.decode(envelope.open_envelope((Path(info["run_dir"]) / "run-object.cbor").read_bytes())["body"])
    return dict(run_object), info


def apply_trunk_environment(run_object: dict) -> dict:
    """What a learner's trunk binding exports from the SEALED run object before it reads a relay (the
    relays, the home map, the router family, the fragment count): a reader of the published trunk state
    must run under the same values or the transport refuses the run's map. Nothing here is a choice of
    this process: every value comes from the run object."""
    from mesh.runtime.legacy_trunk_binding import _apply_policy_process_env

    return _apply_policy_process_env(dict(run_object.get("legacy_trunk_home") or {}))


def relay_endpoints(run_object: dict, info: dict) -> list[str]:
    lth = run_object.get("legacy_trunk_home") or {}
    eps = [str(e) for e in (lth.get("relays") or ()) if str(e).strip()]
    if not eps:
        eps = [str(r.get("endpoint") or r.get("addr") or "") for r in (info.get("relays") or ()) if isinstance(r, dict)]
    return [e for e in eps if e]


def fleet_source(*, genesis_dir: str = "", work_dir: str = "", cache_dir: str = "", corpus_seed_file: str = "", keep_versions: int = 256,
                 poll_s: float = 2.0, **options: Any) -> Any:
    from mesh.guards.spot_corpus import CorpusBlocks
    from mesh.guards.spot_sources import PubFollower, learner_absolute_decoder, relay_reader

    work = Path(work_dir).resolve()
    run_object, info = load_run(work)
    apply_trunk_environment(run_object)
    try:
        from mesh.guards.spot_stack import fleet_stack_and_source          # the replay on the run's own construction
    except ImportError as exc:
        raise RuntimeError(f"the replay stack from a genesis export is not in this tree: {exc}") from None
    corpus = CorpusBlocks.from_work_dir(work, seed_file=corpus_seed_file, run_object=run_object)
    stack, make_source = fleet_stack_and_source(run_object=run_object, info=info, work_dir=str(work), **options)
    follower = PubFollower(dict(enumerate(stack.layouts)), relay_reader(relay_endpoints(run_object, info), str(run_object["run_id"])),
                           cache_dir=cache_dir or str(work / "spot_validator" / "pub_cache"), decode_absolute=learner_absolute_decoder(),
                           keep_versions=int(keep_versions))
    stop = threading.Event()

    def follow() -> None:
        while not stop.is_set():
            try:
                follower.poll_once()
            except Exception:  # noqa: BLE001 - the follower counts its own errors; never end the thread
                pass
            stop.wait(float(poll_s))

    threading.Thread(target=follow, name="spot-follower", daemon=True).start()
    source = make_source(follower=follower, corpus=corpus)
    source.stack = stack
    source._stop_following = stop
    return source
