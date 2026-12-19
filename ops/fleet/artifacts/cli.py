"""python -m ops.fleet.artifacts — prepare, assemble, validate, mint-token."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .ceremony import (
    assemble,
    install_peer_refresh,
    load_spec,
    load_work_spec,
    mint_token,
    prepare,
    prepare_peer_refresh,
    read_pubkey,
    read_seed,
    refuse_secret_argv,
    validate_run_dir,
)
from .layout import CLI_EXAMPLES, RUN_DIR_FILES, ArtifactError


def _print_report(report: dict) -> None:
    def emit(prefix, value):
        if isinstance(value, bytes):
            print(f"{prefix}={value.hex()}")
        elif isinstance(value, dict):
            for key, item in sorted(value.items(), key=lambda kv: str(kv[0])):
                emit(f"{prefix}.{key}" if prefix else str(key), item)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                emit(f"{prefix}.{i}", item)
        elif value is True or value is False:
            print(f"{prefix}={'true' if value else 'false'}")
        else:
            print(f"{prefix}={value}")

    for key, value in sorted(report.items(), key=lambda kv: str(kv[0])):
        emit(str(key), value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ops.fleet.artifacts",
        description=(
            "Author and validate sealed fleet run artifacts. Production root "
            "signing is offline: prepare emits canonical unsigned requests; "
            "assemble verifies returned envelopes. No production-root signer."
        ),
        epilog=CLI_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--filenames",
        action="store_true",
        help="print required run-dir filenames and exit",
    )
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("prepare", help="emit canonical unsigned sign requests")
    p.add_argument("--spec", type=Path, help="JSON spec (required to create a work dir)")
    p.add_argument("--work", type=Path, required=True, help="ceremony work directory")

    a = sub.add_parser("assemble", help="validate signatures and write the run directory")
    a.add_argument("--work", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True, help="fresh run directory")

    v = sub.add_parser("validate", help="validate a complete run directory")
    v.add_argument("--run-dir", type=Path, required=True)
    v.add_argument("--now-ms", type=int, required=True)
    v.add_argument("--seq-len", type=int, default=None)

    m = sub.add_parser("mint-token", help="mint a JoinToken to a file (never argv)")
    m.add_argument("--run-dir", type=Path, required=True)
    m.add_argument("--node-pubkey", type=Path, required=True, help="32-byte public key file")
    m.add_argument("--issuer-key", type=Path, required=True, help="0600 32-byte issuer seed file")
    m.add_argument("--capacity-class", required=True)
    m.add_argument("--token-id", required=True, help="32 lowercase hex")
    m.add_argument("--not-before-unix-ms", type=int, required=True)
    m.add_argument("--expiry-unix-ms", type=int, required=True)
    m.add_argument(
        "--now-ms",
        type=int,
        default=None,
        help="validate the run at this unix time in ms; default is the current time",
    )
    m.add_argument("--out", type=Path, required=True)

    refresh = sub.add_parser(
        "refresh-peers",
        help="re-emit unsigned peer records before the 10 minute expiry",
    )
    refresh_sub = refresh.add_subparsers(dest="refresh_cmd", required=True)
    prepare_refresh = refresh_sub.add_parser("prepare", help="write unsigned refresh requests")
    prepare_refresh.add_argument("--run-dir", type=Path, required=True)
    prepare_refresh.add_argument("--work", type=Path, required=True)
    prepare_refresh.add_argument("--now-ms", type=int, required=True)
    install_refresh = refresh_sub.add_parser("install", help="install signed refresh requests")
    install_refresh.add_argument("--run-dir", type=Path, required=True)
    install_refresh.add_argument("--work", type=Path, required=True)
    install_refresh.add_argument("--now-ms", type=int, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        refuse_secret_argv(argv)
    except ArtifactError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    if args.filenames or args.cmd is None:
        if args.cmd is None and not args.filenames and not argv:
            parser.print_help()
            print("\nRun-dir files: " + " ".join(RUN_DIR_FILES))
            return 0
        if args.filenames:
            print("\n".join(RUN_DIR_FILES))
            return 0
        parser.print_help()
        return 0
    try:
        if args.cmd == "prepare":
            work = args.work
            if args.spec is None:
                if not (work / "spec.cbor").is_file():
                    raise ArtifactError("prepare --spec is required to create a work directory")
                spec = load_work_spec(work)
            else:
                spec = load_spec(args.spec)
            pending = prepare(spec, work)
            print(f"work={work}")
            print(f"pending={len(pending)}")
            for req in pending:
                print(f"pending_id={req['id']}")
                print(f"pending_record={req['record']}")
                print(f"pending_signer={req['signer_role']}")
                print(f"pending_body_sha256={req['body_sha256'].hex()}")
            if not pending:
                print("pending=0")
            return 0
        if args.cmd == "assemble":
            report = assemble(args.work, args.out)
            _print_report(report)
            return 0
        if args.cmd == "validate":
            report = validate_run_dir(args.run_dir, now_ms=args.now_ms, seq_len=args.seq_len)
            _print_report(report)
            return 0
        if args.cmd == "refresh-peers" and args.refresh_cmd == "prepare":
            pending = prepare_peer_refresh(args.run_dir, args.work, args.now_ms)
            print(f"work={args.work}")
            print(f"pending={len(pending)}")
            for req in pending:
                print(f"pending_id={req['id']}")
                print(f"pending_record={req['record']}")
                print(f"pending_signer={req['signer_role']}")
                print(f"pending_body_sha256={req['body_sha256'].hex()}")
            return 0
        if args.cmd == "refresh-peers" and args.refresh_cmd == "install":
            report = install_peer_refresh(args.run_dir, args.work, args.now_ms)
            _print_report(report)
            return 0
        if args.cmd == "mint-token":
            report = mint_token(
                run_dir=args.run_dir,
                node_pubkey=read_pubkey(args.node_pubkey),
                issuer_seed=read_seed(args.issuer_key),
                capacity_class=args.capacity_class,
                token_id=args.token_id,
                not_before_unix_ms=args.not_before_unix_ms,
                expiry_unix_ms=args.expiry_unix_ms,
                out=args.out,
                now_ms=args.now_ms,
            )
            # Never print token bytes. token_id and output hash only.
            print(f"token_id={report['token_id']}")
            print(f"wrote={report['out']}")
            print(f"sha256={report['sha256']}")
            print(f"capacity_class={report['capacity_class']}")
            return 0
        parser.print_help()
        return 0
    except ArtifactError as exc:
        print(f"{exc.status}: {exc}" if exc.status else str(exc), file=sys.stderr)
        return 2 if exc.incomplete else 1
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
