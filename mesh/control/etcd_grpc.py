"""Native etcd v3 gRPC + mTLS transport for ``EtcdControlStore`` (Item 4).

When etcd RBAC auth (``etcdctl auth enable``) is active alongside ``--client-cert-auth=true``,
etcd v3.5 rejects HTTP gRPC-gateway requests carrying a client certificate with a CommonName
(``CommonName of client sending a request against gateway will be ignored and not used as expected``).
Speaking etcd's native HTTP/2 gRPC API directly allows etcd itself to extract the X.509 client
certificate CommonName on every RPC, enforce RBAC prefix permissions natively, and enforce
``--client-crl-file`` live revocation with zero proxy and zero passwords.

Uses ``google.protobuf.descriptor_pb2`` + ``json_format`` so all request/response dicts produced
and consumed by ``EtcdControlStore`` convert 1-to-1 with etcd v3's canonical protobuf wire schema.
"""
from __future__ import annotations

import ipaddress
import os
import socket
import threading
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

# Ensure gRPC uses libc getaddrinfo (reading /etc/hosts) rather than c-ares, which ignores /etc/hosts.
os.environ.setdefault("GRPC_DNS_RESOLVER", "native")

import grpc
from google.protobuf import descriptor_pb2, descriptor_pool, json_format, message_factory

_FDP = descriptor_pb2.FieldDescriptorProto
_T_BYTES = _FDP.TYPE_BYTES
_T_INT64 = _FDP.TYPE_INT64
_T_UINT64 = _FDP.TYPE_UINT64
_T_BOOL = _FDP.TYPE_BOOL
_T_STRING = _FDP.TYPE_STRING
_T_ENUM = _FDP.TYPE_ENUM
_T_MSG = _FDP.TYPE_MESSAGE
_L_OPT = _FDP.LABEL_OPTIONAL
_L_REP = _FDP.LABEL_REPEATED

_POOL_LOCK = threading.Lock()
_MSGS: dict[str, Any] | None = None


def _add_field(msg, name: str, number: int, typ: int, *, label: int = _L_OPT, type_name: str = "") -> None:
    f = msg.field.add()
    f.name = name
    f.number = number
    f.label = label
    f.type = typ
    if type_name:
        f.type_name = type_name


def _add_enum(parent, name: str, values: list[tuple[str, int]]) -> None:
    e = parent.enum_type.add()
    e.name = name
    for vname, vnum in values:
        v = e.value.add()
        v.name = vname
        v.number = vnum


def _build_messages() -> dict[str, Any]:
    global _MSGS
    with _POOL_LOCK:
        if _MSGS is not None:
            return _MSGS
        pool = descriptor_pool.DescriptorPool()

        # 1. mvccpb
        mvcc = descriptor_pb2.FileDescriptorProto()
        mvcc.name = "mesh_etcd_mvccpb.proto"
        mvcc.package = "mvccpb"
        mvcc.syntax = "proto3"

        kv = mvcc.message_type.add()
        kv.name = "KeyValue"
        _add_field(kv, "key", 1, _T_BYTES)
        _add_field(kv, "create_revision", 2, _T_INT64)
        _add_field(kv, "mod_revision", 3, _T_INT64)
        _add_field(kv, "version", 4, _T_INT64)
        _add_field(kv, "value", 5, _T_BYTES)
        _add_field(kv, "lease", 6, _T_INT64)

        ev = mvcc.message_type.add()
        ev.name = "Event"
        _add_enum(ev, "EventType", [("PUT", 0), ("DELETE", 1)])
        _add_field(ev, "type", 1, _T_ENUM, type_name=".mvccpb.Event.EventType")
        _add_field(ev, "kv", 2, _T_MSG, type_name=".mvccpb.KeyValue")
        _add_field(ev, "prev_kv", 3, _T_MSG, type_name=".mvccpb.KeyValue")

        pool.Add(mvcc)

        # 1b. authpb (for etcdserverpb.Auth RBAC RPCs)
        authpb = descriptor_pb2.FileDescriptorProto()
        authpb.name = "mesh_etcd_authpb.proto"
        authpb.package = "authpb"
        authpb.syntax = "proto3"

        perm = authpb.message_type.add()
        perm.name = "Permission"
        _add_enum(perm, "Type", [("READ", 0), ("WRITE", 1), ("READWRITE", 2)])
        _add_field(perm, "permType", 1, _T_ENUM, type_name=".authpb.Permission.Type")
        _add_field(perm, "key", 2, _T_BYTES)
        _add_field(perm, "range_end", 3, _T_BYTES)

        uao = authpb.message_type.add()
        uao.name = "UserAddOptions"
        _add_field(uao, "no_password", 1, _T_BOOL)

        pool.Add(authpb)

        # 2. etcdserverpb
        rpc = descriptor_pb2.FileDescriptorProto()
        rpc.name = "mesh_etcd_rpc.proto"
        rpc.package = "etcdserverpb"
        rpc.syntax = "proto3"
        rpc.dependency.append("mesh_etcd_mvccpb.proto")
        rpc.dependency.append("mesh_etcd_authpb.proto")

        hdr = rpc.message_type.add()
        hdr.name = "ResponseHeader"
        _add_field(hdr, "cluster_id", 1, _T_UINT64)
        _add_field(hdr, "member_id", 2, _T_UINT64)
        _add_field(hdr, "revision", 3, _T_INT64)
        _add_field(hdr, "raft_term", 4, _T_UINT64)

        # Range
        rr = rpc.message_type.add()
        rr.name = "RangeRequest"
        _add_enum(rr, "SortOrder", [("NONE", 0), ("ASCEND", 1), ("DESCEND", 2)])
        _add_enum(rr, "SortTarget", [("KEY", 0), ("VERSION", 1), ("CREATE", 2), ("MOD", 3), ("VALUE", 4)])
        _add_field(rr, "key", 1, _T_BYTES)
        _add_field(rr, "range_end", 2, _T_BYTES)
        _add_field(rr, "limit", 3, _T_INT64)
        _add_field(rr, "revision", 4, _T_INT64)
        _add_field(rr, "sort_order", 5, _T_ENUM, type_name=".etcdserverpb.RangeRequest.SortOrder")
        _add_field(rr, "sort_target", 6, _T_ENUM, type_name=".etcdserverpb.RangeRequest.SortTarget")
        _add_field(rr, "serializable", 7, _T_BOOL)
        _add_field(rr, "keys_only", 8, _T_BOOL)
        _add_field(rr, "count_only", 9, _T_BOOL)
        _add_field(rr, "min_mod_revision", 10, _T_INT64)
        _add_field(rr, "max_mod_revision", 11, _T_INT64)
        _add_field(rr, "min_create_revision", 12, _T_INT64)
        _add_field(rr, "max_create_revision", 13, _T_INT64)

        rresp = rpc.message_type.add()
        rresp.name = "RangeResponse"
        _add_field(rresp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(rresp, "kvs", 2, _T_MSG, label=_L_REP, type_name=".mvccpb.KeyValue")
        _add_field(rresp, "more", 3, _T_BOOL)
        _add_field(rresp, "count", 4, _T_INT64)

        # Put
        pr = rpc.message_type.add()
        pr.name = "PutRequest"
        _add_field(pr, "key", 1, _T_BYTES)
        _add_field(pr, "value", 2, _T_BYTES)
        _add_field(pr, "lease", 3, _T_INT64)
        _add_field(pr, "prev_kv", 4, _T_BOOL)
        _add_field(pr, "ignore_value", 5, _T_BOOL)
        _add_field(pr, "ignore_lease", 6, _T_BOOL)

        presp = rpc.message_type.add()
        presp.name = "PutResponse"
        _add_field(presp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(presp, "prev_kv", 2, _T_MSG, type_name=".mvccpb.KeyValue")

        # DeleteRange
        dr = rpc.message_type.add()
        dr.name = "DeleteRangeRequest"
        _add_field(dr, "key", 1, _T_BYTES)
        _add_field(dr, "range_end", 2, _T_BYTES)
        _add_field(dr, "prev_kv", 3, _T_BOOL)

        dresp = rpc.message_type.add()
        dresp.name = "DeleteRangeResponse"
        _add_field(dresp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(dresp, "deleted", 2, _T_INT64)
        _add_field(dresp, "prev_kvs", 3, _T_MSG, label=_L_REP, type_name=".mvccpb.KeyValue")

        # Compare / RequestOp / ResponseOp / Txn
        cmp_m = rpc.message_type.add()
        cmp_m.name = "Compare"
        _add_enum(cmp_m, "CompareResult", [("EQUAL", 0), ("GREATER", 1), ("LESS", 2), ("NOT_EQUAL", 3)])
        _add_enum(cmp_m, "CompareTarget", [("VERSION", 0), ("CREATE", 1), ("MOD", 2), ("VALUE", 3), ("LEASE", 4)])
        _add_field(cmp_m, "result", 1, _T_ENUM, type_name=".etcdserverpb.Compare.CompareResult")
        _add_field(cmp_m, "target", 2, _T_ENUM, type_name=".etcdserverpb.Compare.CompareTarget")
        _add_field(cmp_m, "key", 3, _T_BYTES)
        _add_field(cmp_m, "version", 4, _T_INT64)
        _add_field(cmp_m, "create_revision", 5, _T_INT64)
        _add_field(cmp_m, "mod_revision", 6, _T_INT64)
        _add_field(cmp_m, "value", 7, _T_BYTES)
        _add_field(cmp_m, "lease", 8, _T_INT64)
        _add_field(cmp_m, "range_end", 64, _T_BYTES)

        req_op = rpc.message_type.add()
        req_op.name = "RequestOp"
        _add_field(req_op, "request_range", 1, _T_MSG, type_name=".etcdserverpb.RangeRequest")
        _add_field(req_op, "request_put", 2, _T_MSG, type_name=".etcdserverpb.PutRequest")
        _add_field(req_op, "request_delete_range", 3, _T_MSG, type_name=".etcdserverpb.DeleteRangeRequest")
        _add_field(req_op, "request_txn", 4, _T_MSG, type_name=".etcdserverpb.TxnRequest")

        resp_op = rpc.message_type.add()
        resp_op.name = "ResponseOp"
        _add_field(resp_op, "response_range", 1, _T_MSG, type_name=".etcdserverpb.RangeResponse")
        _add_field(resp_op, "response_put", 2, _T_MSG, type_name=".etcdserverpb.PutResponse")
        _add_field(resp_op, "response_delete_range", 3, _T_MSG, type_name=".etcdserverpb.DeleteRangeResponse")
        _add_field(resp_op, "response_txn", 4, _T_MSG, type_name=".etcdserverpb.TxnResponse")

        txn_r = rpc.message_type.add()
        txn_r.name = "TxnRequest"
        _add_field(txn_r, "compare", 1, _T_MSG, label=_L_REP, type_name=".etcdserverpb.Compare")
        _add_field(txn_r, "success", 2, _T_MSG, label=_L_REP, type_name=".etcdserverpb.RequestOp")
        _add_field(txn_r, "failure", 3, _T_MSG, label=_L_REP, type_name=".etcdserverpb.RequestOp")

        txn_resp = rpc.message_type.add()
        txn_resp.name = "TxnResponse"
        _add_field(txn_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(txn_resp, "succeeded", 2, _T_BOOL)
        _add_field(txn_resp, "responses", 3, _T_MSG, label=_L_REP, type_name=".etcdserverpb.ResponseOp")

        # Lease
        lg_r = rpc.message_type.add()
        lg_r.name = "LeaseGrantRequest"
        _add_field(lg_r, "TTL", 1, _T_INT64)
        _add_field(lg_r, "ID", 2, _T_INT64)

        lg_resp = rpc.message_type.add()
        lg_resp.name = "LeaseGrantResponse"
        _add_field(lg_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(lg_resp, "ID", 2, _T_INT64)
        _add_field(lg_resp, "TTL", 3, _T_INT64)
        _add_field(lg_resp, "error", 4, _T_STRING)

        lr_r = rpc.message_type.add()
        lr_r.name = "LeaseRevokeRequest"
        _add_field(lr_r, "ID", 1, _T_INT64)

        lr_resp = rpc.message_type.add()
        lr_resp.name = "LeaseRevokeResponse"
        _add_field(lr_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")

        lka_r = rpc.message_type.add()
        lka_r.name = "LeaseKeepAliveRequest"
        _add_field(lka_r, "ID", 1, _T_INT64)

        lka_resp = rpc.message_type.add()
        lka_resp.name = "LeaseKeepAliveResponse"
        _add_field(lka_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(lka_resp, "ID", 2, _T_INT64)
        _add_field(lka_resp, "TTL", 3, _T_INT64)

        lttl_r = rpc.message_type.add()
        lttl_r.name = "LeaseTimeToLiveRequest"
        _add_field(lttl_r, "ID", 1, _T_INT64)
        _add_field(lttl_r, "keys", 2, _T_BOOL)

        lttl_resp = rpc.message_type.add()
        lttl_resp.name = "LeaseTimeToLiveResponse"
        _add_field(lttl_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(lttl_resp, "ID", 2, _T_INT64)
        _add_field(lttl_resp, "TTL", 3, _T_INT64)
        _add_field(lttl_resp, "grantedTTL", 4, _T_INT64)
        _add_field(lttl_resp, "keys", 5, _T_BYTES, label=_L_REP)

        # Watch
        wcr = rpc.message_type.add()
        wcr.name = "WatchCreateRequest"
        _add_field(wcr, "key", 1, _T_BYTES)
        _add_field(wcr, "range_end", 2, _T_BYTES)
        _add_field(wcr, "start_revision", 3, _T_INT64)
        _add_field(wcr, "progress_notify", 4, _T_BOOL)
        _add_field(wcr, "prev_kv", 6, _T_BOOL)
        _add_field(wcr, "watch_id", 7, _T_INT64)
        _add_field(wcr, "fragment", 8, _T_BOOL)

        wcan = rpc.message_type.add()
        wcan.name = "WatchCancelRequest"
        _add_field(wcan, "watch_id", 1, _T_INT64)

        wprog = rpc.message_type.add()
        wprog.name = "WatchProgressRequest"

        wr = rpc.message_type.add()
        wr.name = "WatchRequest"
        _add_field(wr, "create_request", 1, _T_MSG, type_name=".etcdserverpb.WatchCreateRequest")
        _add_field(wr, "cancel_request", 2, _T_MSG, type_name=".etcdserverpb.WatchCancelRequest")
        _add_field(wr, "progress_request", 3, _T_MSG, type_name=".etcdserverpb.WatchProgressRequest")

        wresp = rpc.message_type.add()
        wresp.name = "WatchResponse"
        _add_field(wresp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(wresp, "watch_id", 2, _T_INT64)
        _add_field(wresp, "created", 3, _T_BOOL)
        _add_field(wresp, "canceled", 4, _T_BOOL)
        _add_field(wresp, "compact_revision", 5, _T_INT64)
        _add_field(wresp, "cancel_reason", 6, _T_STRING)
        _add_field(wresp, "fragment", 7, _T_BOOL)
        _add_field(wresp, "events", 11, _T_MSG, label=_L_REP, type_name=".mvccpb.Event")

        # Cluster / Member
        mem = rpc.message_type.add()
        mem.name = "Member"
        _add_field(mem, "ID", 1, _T_UINT64)
        _add_field(mem, "name", 2, _T_STRING)
        _add_field(mem, "peerURLs", 3, _T_STRING, label=_L_REP)
        _add_field(mem, "clientURLs", 4, _T_STRING, label=_L_REP)
        _add_field(mem, "isLearner", 5, _T_BOOL)

        ml_r = rpc.message_type.add()
        ml_r.name = "MemberListRequest"
        _add_field(ml_r, "linearizable", 1, _T_BOOL)

        ml_resp = rpc.message_type.add()
        ml_resp.name = "MemberListResponse"
        _add_field(ml_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(ml_resp, "members", 2, _T_MSG, label=_L_REP, type_name=".etcdserverpb.Member")

        ma_r = rpc.message_type.add()
        ma_r.name = "MemberAddRequest"
        _add_field(ma_r, "peerURLs", 1, _T_STRING, label=_L_REP)
        _add_field(ma_r, "isLearner", 2, _T_BOOL)

        ma_resp = rpc.message_type.add()
        ma_resp.name = "MemberAddResponse"
        _add_field(ma_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(ma_resp, "member", 2, _T_MSG, type_name=".etcdserverpb.Member")
        _add_field(ma_resp, "members", 3, _T_MSG, label=_L_REP, type_name=".etcdserverpb.Member")

        mp_r = rpc.message_type.add()
        mp_r.name = "MemberPromoteRequest"
        _add_field(mp_r, "ID", 1, _T_UINT64)

        mp_resp = rpc.message_type.add()
        mp_resp.name = "MemberPromoteResponse"
        _add_field(mp_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(mp_resp, "members", 2, _T_MSG, label=_L_REP, type_name=".etcdserverpb.Member")

        mr_r = rpc.message_type.add()
        mr_r.name = "MemberRemoveRequest"
        _add_field(mr_r, "ID", 1, _T_UINT64)

        mr_resp = rpc.message_type.add()
        mr_resp.name = "MemberRemoveResponse"
        _add_field(mr_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(mr_resp, "members", 2, _T_MSG, label=_L_REP, type_name=".etcdserverpb.Member")

        # Maintenance Status
        st_r = rpc.message_type.add()
        st_r.name = "StatusRequest"

        st_resp = rpc.message_type.add()
        st_resp.name = "StatusResponse"
        _add_field(st_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")
        _add_field(st_resp, "version", 2, _T_STRING)
        _add_field(st_resp, "dbSize", 3, _T_INT64)
        _add_field(st_resp, "leader", 4, _T_UINT64)
        _add_field(st_resp, "raftIndex", 5, _T_UINT64)
        _add_field(st_resp, "raftTerm", 6, _T_UINT64)
        _add_field(st_resp, "raftAppliedIndex", 7, _T_UINT64)
        _add_field(st_resp, "errors", 8, _T_STRING, label=_L_REP)
        _add_field(st_resp, "dbSizeInUse", 9, _T_INT64)
        _add_field(st_resp, "isLearner", 10, _T_BOOL)

        # Auth RBAC RPCs
        for req_n, resp_n, fields in (
            ("AuthEnableRequest", "AuthEnableResponse", ()),
            ("AuthRoleAddRequest", "AuthRoleAddResponse", (("name", 1, _T_STRING, ""),)),
            ("AuthRoleGrantPermissionRequest", "AuthRoleGrantPermissionResponse", (
                ("name", 1, _T_STRING, ""),
                ("perm", 2, _T_MSG, ".authpb.Permission"),
            )),
            ("AuthUserAddRequest", "AuthUserAddResponse", (
                ("name", 1, _T_STRING, ""),
                ("password", 2, _T_STRING, ""),
                ("options", 3, _T_MSG, ".authpb.UserAddOptions"),
            )),
            ("AuthUserGrantRoleRequest", "AuthUserGrantRoleResponse", (
                ("user", 1, _T_STRING, ""),
                ("role", 2, _T_STRING, ""),
            )),
            ("AuthUserDeleteRequest", "AuthUserDeleteResponse", (("name", 1, _T_STRING, ""),)),
        ):
            m_req = rpc.message_type.add()
            m_req.name = req_n
            for fn, fnum, ftyp, ftname in fields:
                _add_field(m_req, fn, fnum, ftyp, type_name=ftname)
            m_resp = rpc.message_type.add()
            m_resp.name = resp_n
            _add_field(m_resp, "header", 1, _T_MSG, type_name=".etcdserverpb.ResponseHeader")

        pool.Add(rpc)

        names = (
            "RangeRequest", "RangeResponse", "TxnRequest", "TxnResponse",
            "LeaseGrantRequest", "LeaseGrantResponse",
            "LeaseRevokeRequest", "LeaseRevokeResponse",
            "LeaseKeepAliveRequest", "LeaseKeepAliveResponse",
            "LeaseTimeToLiveRequest", "LeaseTimeToLiveResponse",
            "WatchRequest", "WatchResponse",
            "MemberListRequest", "MemberListResponse",
            "MemberAddRequest", "MemberAddResponse",
            "MemberPromoteRequest", "MemberPromoteResponse",
            "MemberRemoveRequest", "MemberRemoveResponse",
            "StatusRequest", "StatusResponse",
            "AuthEnableRequest", "AuthEnableResponse",
            "AuthRoleAddRequest", "AuthRoleAddResponse",
            "AuthRoleGrantPermissionRequest", "AuthRoleGrantPermissionResponse",
            "AuthUserAddRequest", "AuthUserAddResponse",
            "AuthUserGrantRoleRequest", "AuthUserGrantRoleResponse",
            "AuthUserDeleteRequest", "AuthUserDeleteResponse",
        )
        _MSGS = {
            n: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"etcdserverpb.{n}"))
            for n in names
        }
        return _MSGS


# HTTP v3 path -> (gRPC method, req_msg_name, resp_msg_name, is_bidi_stream)
_METHODS: dict[str, tuple[str, str, str, bool]] = {
    "/v3/kv/range": ("/etcdserverpb.KV/Range", "RangeRequest", "RangeResponse", False),
    "/v3/kv/txn": ("/etcdserverpb.KV/Txn", "TxnRequest", "TxnResponse", False),
    "/v3/lease/grant": ("/etcdserverpb.Lease/LeaseGrant", "LeaseGrantRequest", "LeaseGrantResponse", False),
    "/v3/lease/keepalive": ("/etcdserverpb.Lease/LeaseKeepAlive", "LeaseKeepAliveRequest", "LeaseKeepAliveResponse", True),
    "/v3/lease/revoke": ("/etcdserverpb.Lease/LeaseRevoke", "LeaseRevokeRequest", "LeaseRevokeResponse", False),
    "/v3/lease/timetolive": ("/etcdserverpb.Lease/LeaseTimeToLive", "LeaseTimeToLiveRequest", "LeaseTimeToLiveResponse", False),
    "/v3/cluster/member/list": ("/etcdserverpb.Cluster/MemberList", "MemberListRequest", "MemberListResponse", False),
    "/v3/cluster/member/add": ("/etcdserverpb.Cluster/MemberAdd", "MemberAddRequest", "MemberAddResponse", False),
    "/v3/cluster/member/promote": ("/etcdserverpb.Cluster/MemberPromote", "MemberPromoteRequest", "MemberPromoteResponse", False),
    "/v3/cluster/member/remove": ("/etcdserverpb.Cluster/MemberRemove", "MemberRemoveRequest", "MemberRemoveResponse", False),
    "/v3/maintenance/status": ("/etcdserverpb.Maintenance/Status", "StatusRequest", "StatusResponse", False),
    "/v3/auth/enable": ("/etcdserverpb.Auth/AuthEnable", "AuthEnableRequest", "AuthEnableResponse", False),
    "/v3/auth/role/add": ("/etcdserverpb.Auth/RoleAdd", "AuthRoleAddRequest", "AuthRoleAddResponse", False),
    "/v3/auth/role/grant": ("/etcdserverpb.Auth/RoleGrantPermission", "AuthRoleGrantPermissionRequest", "AuthRoleGrantPermissionResponse", False),
    "/v3/auth/user/add": ("/etcdserverpb.Auth/UserAdd", "AuthUserAddRequest", "AuthUserAddResponse", False),
    "/v3/auth/user/grant": ("/etcdserverpb.Auth/UserGrantRole", "AuthUserGrantRoleRequest", "AuthUserGrantRoleResponse", False),
    "/v3/auth/user/delete": ("/etcdserverpb.Auth/UserDelete", "AuthUserDeleteRequest", "AuthUserDeleteResponse", False),
}

_GRPC_OPTIONS = [
    ("grpc.max_receive_message_length", 16 * 1024 * 1024),
    ("grpc.max_send_message_length", 16 * 1024 * 1024),
]


def _resolve_target(endpoint: str) -> tuple[str, bool, str | None]:
    """Return ``(grpc_target, is_tls, ssl_target_name_override)``.

    Resolves non-IP hostnames via libc ``socket.getaddrinfo`` so ``/etc/hosts`` entries
    (such as ``voter-0.mesh.internal`` in private VPCs or isolated namespaces) work
    even if gRPC's c-ares resolver was initialized earlier, while preserving strict TLS
    SAN verification against the original hostname via ``grpc.ssl_target_name_override``.
    """
    u = urlsplit(endpoint)
    host = u.hostname or ""
    port = u.port or (443 if u.scheme == "https" else 80)
    is_tls = u.scheme == "https"
    if not host:
        return f":{port}", is_tls, None
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False
    if is_ip:
        target = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        return target, is_tls, None
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        if infos:
            addr = infos[0][4][0]
            if ":" in addr:
                return f"ipv6:[{addr}]:{port}", is_tls, host
            return f"ipv4:{addr}:{port}", is_tls, host
    except OSError:
        pass
    return f"{host}:{port}", is_tls, None


def _target_of(endpoint: str) -> tuple[str, bool]:
    target, is_tls, _ = _resolve_target(endpoint)
    return target, is_tls


def _make_channel(endpoint: str, tls_paths: tuple[str, str, str] | None) -> grpc.Channel:
    target, is_tls, sni_override = _resolve_target(endpoint)
    opts = list(_GRPC_OPTIONS)
    if sni_override:
        opts.append(("grpc.ssl_target_name_override", sni_override))
        opts.append(("grpc.default_authority", sni_override))
    if not is_tls:
        return grpc.insecure_channel(target, options=opts)
    if tls_paths is None or not tls_paths[0]:
        raise RuntimeError("etcd gRPC TLS requires CA certificate path")
    ca_path, cert_path, key_path = tls_paths
    root_certs = Path(ca_path).read_bytes()
    priv_key = Path(key_path).read_bytes() if key_path else None
    cert_chain = Path(cert_path).read_bytes() if cert_path else None
    creds = grpc.ssl_channel_credentials(
        root_certificates=root_certs,
        private_key=priv_key,
        certificate_chain=cert_chain,
    )
    return grpc.secure_channel(target, creds, options=opts)


def _to_dict(msg) -> dict[str, Any]:
    return json_format.MessageToDict(msg, preserving_proto_field_name=True)


def _from_dict(cls, body: dict[str, Any]):
    return json_format.ParseDict(body, cls(), ignore_unknown_fields=False)


class GrpcPool:
    """Thread-safe pool of native etcd v3 gRPC channels keyed by endpoint URL."""

    def __init__(self, tls_paths: tuple[str, str, str] | None) -> None:
        self._tls_paths = tls_paths
        self._lock = threading.Lock()
        self._channels: dict[str, grpc.Channel] = {}

    def channel(self, endpoint: str) -> grpc.Channel:
        with self._lock:
            ch = self._channels.get(endpoint)
            if ch is None:
                ch = _make_channel(endpoint, self._tls_paths)
                self._channels[endpoint] = ch
            return ch

    def drop(self, endpoint: str) -> None:
        with self._lock:
            ch = self._channels.pop(endpoint, None)
        if ch is not None:
            try:
                ch.close()
            except Exception:
                pass

    def close_all(self) -> None:
        with self._lock:
            chs = list(self._channels.values())
            self._channels.clear()
        for ch in chs:
            try:
                ch.close()
            except Exception:
                pass

    def call(self, endpoint: str, path: str, body: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        spec = _METHODS.get(path)
        if spec is None:
            raise ValueError(f"unsupported etcd gRPC path {path!r}")
        method, req_name, resp_name, is_bidi = spec
        msgs = _build_messages()
        req_cls, resp_cls = msgs[req_name], msgs[resp_name]
        req_msg = _from_dict(req_cls, body)
        ch = self.channel(endpoint)
        if not is_bidi:
            stub = ch.unary_unary(
                method,
                request_serializer=req_cls.SerializeToString,
                response_deserializer=resp_cls.FromString,
            )
            resp = stub(req_msg, timeout=timeout)
            return _to_dict(resp)
        # LeaseKeepAlive is stream-stream: send 1 request, receive 1 response.
        stub = ch.stream_stream(
            method,
            request_serializer=req_cls.SerializeToString,
            response_deserializer=resp_cls.FromString,
        )
        stream = stub(iter([req_msg]), timeout=timeout)
        try:
            resp = next(stream)
            return {"result": _to_dict(resp)}
        finally:
            try:
                stream.cancel()
            except Exception:
                pass

    def watch_stream(
        self,
        endpoint: str,
        req_body: dict[str, Any],
        *,
        stop_event: threading.Event,
    ) -> tuple[Any, Iterator[dict[str, Any]]]:
        msgs = _build_messages()
        req_cls, resp_cls = msgs["WatchRequest"], msgs["WatchResponse"]
        req_msg = _from_dict(req_cls, req_body)
        ch = self.channel(endpoint)
        stub = ch.stream_stream(
            "/etcdserverpb.Watch/Watch",
            request_serializer=req_cls.SerializeToString,
            response_deserializer=resp_cls.FromString,
        )

        def _req_iter():
            yield req_msg
            stop_event.wait()

        call_obj = stub(_req_iter())

        def _resp_iter() -> Iterator[dict[str, Any]]:
            for msg in call_obj:
                yield _to_dict(msg)

        return call_obj, _resp_iter()
