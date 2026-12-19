"""Refuse a participant build context that contains a secret or a public IPv4.

The build script runs this against the staged tree: every file copied into
the image context, not only the Dockerfile. There is no exemption list and
no lockfile is skipped. [DECISION] A file that is not valid UTF-8 is still
scanned for ASCII address and secret byte patterns. Non-text bytes that
happen to form a dotted quad fail the build; that is the closed direction.
A dotted quad glued to a preceding ASCII letter is a section token, not an
address. A separated numeric literal is still refused.

[DECISION] In a file named ``uv.lock`` only, a dotted quad is not an address
when it is exactly one of: the ``version`` value of a ``[[package]]`` entry
that parses as a PEP 440 version; the version component of a wheel or sdist
filename in that package's ``url`` whose distribution name and version match
the package; or a dependency-pin ``version`` equal to a validated version of the named
package. A pin is a direct array element of ``dependencies`` or
``dev-dependencies`` on the ``[[package]]`` table, or of an array under
``[package.optional-dependencies]`` / ``[package.dev-dependencies]``. A
nested table or a nested array with the same keys is not a pin. A dotted
key and a quoted header are not a pin. ``[[package]]`` is recognized
only as a bare key; a quoted package header does not line up, so no span is
dropped. The filename span is only the ``url``
of a direct ``wheels`` element or of the ``sdist`` table on the
``[[package]]`` table itself. URL hosts, comments, every
other field, every other file, and the secret scan still see the raw bytes. A lockfile that does not
parse, or whose structure this walker cannot line up with the TOML parser,
keeps every span in the address scan.
"""

from __future__ import annotations

import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

_SECRET = re.compile(rb"BEGIN (?:OPENSSH|RSA|PRIVATE) KEY|AKIA[0-9A-Z]{16}")
_IPV4 = re.compile(rb"(?<![0-9A-Za-z])(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
_CANON_NAME = re.compile(r"[-_.]+")
_PEP440_RE = re.compile(
    r"(?:(?P<epoch>[0-9]+)!)?"
    r"(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?:[-_.]?(?P<pre_l>alpha|beta|preview|pre|rc|a|b|c)[-_.]?(?P<pre_n>[0-9]+)?)?"
    r"(?:(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n>[0-9]+)?)|(?:-(?P<post_n1>[0-9]+)))?"
    r"(?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>[0-9]+)?)?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?",
    re.IGNORECASE,
)
_BUILD_TAG = re.compile(r"[0-9][0-9A-Za-z_]*")
_DIST_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.]*")
_SDIST_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class ContextRejected(Exception):
    """The staged tree must not be sent to the image builder."""


def _public(addr: str) -> bool:
    parts = addr.split(".")
    try:
        nums = [int(part) for part in parts]
    except ValueError:
        return False
    if len(nums) != 4 or any(part > 255 for part in nums):
        return False
    first, second = nums[0], nums[1]
    if first in {0, 10, 127}:
        return False
    if first == 192 and second == 168:
        return False
    if first == 172 and 16 <= second <= 31:
        return False
    return True


class _LockParseError(Exception):
    """The uv.lock walker lost the document structure. Scan every byte."""


def _pep440(value: str) -> bool:
    match = _PEP440_RE.fullmatch(value)
    if match is None:
        return False
    for part in match.group("release").split("."):
        if len(part) > 1 and part.startswith("0"):
            return False
    epoch = match.group("epoch")
    for number in (
        epoch,
        match.group("pre_n"),
        match.group("post_n"),
        match.group("post_n1"),
        match.group("dev_n"),
    ):
        if number and len(number) > 1 and number.startswith("0"):
            return False
    return True


def _canon_name(name: str) -> str:
    return _CANON_NAME.sub("-", name).lower()


def _parse_dist_filename(filename: str) -> tuple[str, str, int] | None:
    """Return ``(distribution, version, version offset)`` for a wheel or sdist."""
    if filename.endswith(".whl"):
        parts = filename[:-4].split("-")
        if len(parts) == 5:
            dist, version, python, abi, platform = parts
        elif len(parts) == 6:
            dist, version, build, python, abi, platform = parts
            if _BUILD_TAG.fullmatch(build) is None:
                return None
        else:
            return None
        if not all((dist, version, python, abi, platform)):
            return None
        if _DIST_NAME.fullmatch(dist) is None:
            return None
        offset = len(dist) + 1
    elif filename.endswith(".tar.gz"):
        stem = filename[: -len(".tar.gz")]
        dist, sep, version = stem.rpartition("-")
        if not sep or not dist or not version or _SDIST_NAME.fullmatch(dist) is None:
            return None
        offset = len(dist) + 1
    elif filename.endswith(".zip"):
        stem = filename[: -len(".zip")]
        dist, sep, version = stem.rpartition("-")
        if not sep or not dist or not version or _SDIST_NAME.fullmatch(dist) is None:
            return None
        offset = len(dist) + 1
    else:
        return None
    if filename[offset : offset + len(version)] != version or not _pep440(version):
        return None
    return dist, version, offset


def _distribution_version_span(url: str, package_name: str, version: str) -> tuple[int, int] | None:
    """Span of the filename version component. The URL authority is never included."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc or not parts.path:
        return None
    prefix = f"{parts.scheme}://{parts.netloc}"
    if not url.startswith(prefix) or not url[len(prefix) :].startswith(parts.path):
        return None
    raw_segment = parts.path.rsplit("/", 1)[-1]
    if not raw_segment or unquote(raw_segment) != raw_segment:
        return None
    parsed = _parse_dist_filename(raw_segment)
    if parsed is None:
        return None
    dist_name, ver_text, ver_off = parsed
    if _canon_name(dist_name) != _canon_name(package_name) or ver_text != version:
        return None
    seg_start = len(prefix) + parts.path.rfind("/") + 1
    if url[seg_start : seg_start + len(raw_segment)] != raw_segment:
        return None
    start = seg_start + ver_off
    end = start + len(ver_text)
    if start < len(prefix) or url[start:end] != ver_text:
        return None
    return start, end


@dataclass(frozen=True)
class _Tok:
    kind: str
    text: str
    start: int
    end: int
    raw_ok: bool


def _lex_string(text: str, index: int) -> tuple[_Tok, int]:
    if text.startswith(('"""', "'''"), index):
        raise _LockParseError("multiline string")
    quote = text[index]
    index += 1
    start = index
    if quote == "'":
        while index < len(text) and text[index] != "'":
            if text[index] == "\n":
                raise _LockParseError("newline in string")
            index += 1
        if index >= len(text):
            raise _LockParseError("unclosed string")
        body = text[start:index]
        return _Tok("string", body, start, index, True), index + 1
    chars: list[str] = []
    escaped = False
    while index < len(text) and text[index] != '"':
        if text[index] == "\n":
            raise _LockParseError("newline in string")
        if text[index] == "\\":
            escaped = True
            index += 1
            if index >= len(text):
                raise _LockParseError("bad escape")
            esc = text[index]
            simple = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "b": "\b", "f": "\f"}
            if esc in simple:
                chars.append(simple[esc])
                index += 1
            elif esc == "u" and index + 5 <= len(text):
                chars.append(chr(int(text[index + 1 : index + 5], 16)))
                index += 5
            elif esc == "U" and index + 9 <= len(text):
                chars.append(chr(int(text[index + 1 : index + 9], 16)))
                index += 9
            else:
                raise _LockParseError("bad escape")
        else:
            chars.append(text[index])
            index += 1
    if index >= len(text):
        raise _LockParseError("unclosed string")
    raw = text[start:index]
    decoded = "".join(chars)
    return _Tok("string", decoded, start, index, (not escaped) and raw == decoded), index + 1


def _lex(text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in " \t\r\n":
            index += 1
            continue
        if char == "#":
            while index < length and text[index] != "\n":
                index += 1
            continue
        if char in "\"'":
            token, index = _lex_string(text, index)
            tokens.append(token)
            continue
        if char == "[" and text.startswith("[[", index):
            tokens.append(_Tok("punct", "[[", index, index + 2, True))
            index += 2
            continue
        if char == "]" and text.startswith("]]", index):
            tokens.append(_Tok("punct", "]]", index, index + 2, True))
            index += 2
            continue
        if char in "[]{}=,.":
            tokens.append(_Tok("punct", char, index, index + 1, True))
            index += 1
            continue
        start = index
        while index < length and text[index] not in " \t\r\n#[]{}=,.'\"":
            index += 1
        if index == start:
            raise _LockParseError("bad token")
        tokens.append(_Tok("bare", text[start:index], start, index, True))
    return tokens


class _Walker:
    def __init__(self, tokens: list[_Tok], packages: list[dict[str, object]]):
        self.tokens = tokens
        self.i = 0
        self.packages = packages
        self.pkg_index = -1
        self.at_root = False
        self.header = ""
        self.path: list[str] = []
        self.key_parts: tuple[str, ...] = ()
        self.key_any_quoted = False
        self.seen_versions: list[str] = []
        self.spans: list[tuple[int, int]] = []
        versions: dict[str, set[str]] = {}
        for package in packages:
            version = package["version"]
            if isinstance(version, str) and _pep440(version):
                versions.setdefault(_canon_name(str(package["name"])), set()).add(version)
        self.versions_by_name = versions

    def peek(self) -> _Tok | None:
        if self.i >= len(self.tokens):
            return None
        return self.tokens[self.i]

    def pop(self) -> _Tok:
        token = self.peek()
        if token is None:
            raise _LockParseError("truncated")
        self.i += 1
        return token

    def expect(self, text: str) -> None:
        token = self.pop()
        if token.kind != "punct" or token.text != text:
            raise _LockParseError(f"expected {text}")

    def parse_key(self) -> str:
        parts: list[str] = []
        quoted = False
        while True:
            token = self.pop()
            if token.kind not in {"bare", "string"}:
                raise _LockParseError("expected key")
            parts.append(token.text)
            quoted = quoted or token.kind == "string"
            nxt = self.peek()
            if nxt is not None and nxt.kind == "punct" and nxt.text == ".":
                self.pop()
                continue
            self.key_parts = tuple(parts)
            self.key_any_quoted = quoted
            return ".".join(parts)

    def assign(self, key: str, *, distribution: bool = False) -> object:
        self.expect("=")
        parts = self.key_parts
        self.path.extend(parts)
        try:
            return self.parse_value(key, distribution=distribution)
        finally:
            del self.path[-len(parts):]

    def parse_value(
        self,
        key: str | None = None,
        *,
        in_array: bool = False,
        array_depth: int = 0,
        distribution: bool = False,
    ) -> object:
        token = self.peek()
        if token is None:
            raise _LockParseError("expected value")
        if token.kind == "string":
            value = self.pop()
            if distribution:
                self._consider_url(value)
            return value
        if token.kind == "punct" and token.text == "[":
            return self.parse_array(key, depth=array_depth + 1)
        if token.kind == "punct" and token.text == "{":
            return self.parse_inline(in_array=in_array)
        if token.kind == "bare":
            return self.pop()
        raise _LockParseError("expected value")

    def parse_array(self, parent_key: str | None, *, depth: int) -> list[object]:
        self.expect("[")
        items: list[object] = []
        # Only an element of the outermost array is a dependency pin.
        direct = depth == 1
        while True:
            token = self.peek()
            if token is not None and token.kind == "punct" and token.text == "]":
                self.pop()
                return items
            items.append(self.parse_value(parent_key, in_array=direct, array_depth=depth))
            token = self.peek()
            if token is not None and token.kind == "punct" and token.text == ",":
                self.pop()
                continue
            if token is not None and token.kind == "punct" and token.text == "]":
                self.pop()
                return items
            raise _LockParseError("expected array end")

    def parse_inline(self, *, in_array: bool) -> dict[str, object]:
        self.expect("{")
        table: dict[str, object] = {}
        while True:
            token = self.peek()
            if token is None:
                raise _LockParseError("unclosed table")
            if token.kind == "punct" and token.text == "}":
                self.pop()
                break
            key = self.parse_key()
            table[key] = self.assign(key, distribution=self._distribution_url(in_array))
            token = self.peek()
            if token is not None and token.kind == "punct" and token.text == ",":
                self.pop()
                continue
            if token is not None and token.kind == "punct" and token.text == "}":
                self.pop()
                break
            raise _LockParseError("expected table end")
        self._consider_dependency(table, in_array=in_array)
        return table

    def parse_document(self) -> None:
        while self.peek() is not None:
            token = self.peek()
            assert token is not None
            if token.kind == "punct" and token.text == "[[":
                self.pop()
                self.parse_key()
                self.expect("]]")
                if self.key_parts == ("package",) and not self.key_any_quoted:
                    self.pkg_index += 1
                    if self.pkg_index >= len(self.packages):
                        raise _LockParseError("extra package")
                    self.at_root = True
                    self.header = "package"
                else:
                    self.pkg_index = -1
                    self.at_root = False
                    self.header = ""
                continue
            if token.kind == "punct" and token.text == "[":
                self.pop()
                self.parse_key()
                self.expect("]")
                self.at_root = False
                parts = self.key_parts
                pin_header = parts in {
                    ("package", "optional-dependencies"),
                    ("package", "dev-dependencies"),
                }
                if not self.key_any_quoted and pin_header:
                    self.header = ".".join(parts)
                elif not self.key_any_quoted and parts and parts[0] == "package":
                    self.header = ""
                else:
                    self.header = ""
                    self.pkg_index = -1
                continue
            key = self.parse_key()
            value = self.assign(key)
            if self.at_root and key == "version" and self.pkg_index >= 0:
                if not isinstance(value, _Tok) or value.kind != "string":
                    raise _LockParseError("package version is not a string")
                expected = self.packages[self.pkg_index]["version"]
                if value.text != expected:
                    raise _LockParseError("package version mismatch")
                self.seen_versions.append(value.text)
                if value.raw_ok and isinstance(expected, str) and _pep440(expected):
                    self.spans.append((value.start, value.end))
        if self.seen_versions != [package["version"] for package in self.packages]:
            raise _LockParseError("package walk diverged")

    def _consider_url(self, token: _Tok) -> None:
        if self.pkg_index < 0 or not token.raw_ok:
            return
        package = self.packages[self.pkg_index]
        version = package["version"]
        urls = package["urls"]
        if not isinstance(version, str) or not isinstance(urls, set) or token.text not in urls:
            return
        if not _pep440(version):
            return
        loc = _distribution_version_span(token.text, str(package["name"]), version)
        if loc is None:
            return
        start, end = loc
        if token.text[start:end] != version:
            return
        self.spans.append((token.start + start, token.start + end))

    def _distribution_url(self, in_array: bool) -> bool:
        # [DECISION] Only the uv distribution fields. A copy of the same URL
        # under any other key stays in the address scan.
        if (
            not self.at_root
            or self.header != "package"
            or self.key_parts != ("url",)
            or self.pkg_index < 0
        ):
            return False
        path = tuple(self.path)
        if path == ("wheels",) and in_array:
            return True
        return path == ("sdist",) and not in_array

    def _consider_dependency(self, table: dict[str, object], *, in_array: bool) -> None:
        # Direct array elements only. A nested table or a nested array stays scanned.
        if not in_array:
            return
        path = tuple(self.path)
        if self.header == "package" and path in {("dependencies",), ("dev-dependencies",)}:
            pass
        elif (
            self.header in {"package.optional-dependencies", "package.dev-dependencies"}
            and len(path) == 1
            and "." not in path[0]
        ):
            pass
        else:
            return
        name = table.get("name")
        version = table.get("version")
        if not isinstance(name, _Tok) or not isinstance(version, _Tok):
            return
        if name.kind != "string" or version.kind != "string" or not version.raw_ok:
            return
        if not _pep440(version.text):
            return
        allowed = self.versions_by_name.get(_canon_name(name.text), ())
        if version.text in allowed:
            self.spans.append((version.start, version.end))


def _packages_from_doc(doc: object) -> list[dict[str, object]] | None:
    if not isinstance(doc, dict):
        return None
    raw = doc.get("package")
    if raw is None:
        return []
    if not isinstance(raw, list):
        return None
    packages: list[dict[str, object]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        name = entry.get("name")
        version = entry.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            return None
        urls: set[str] = set()
        sdist = entry.get("sdist")
        if sdist is not None:
            if not isinstance(sdist, dict) or not isinstance(sdist.get("url"), str):
                return None
            urls.add(sdist["url"])
        wheels = entry.get("wheels")
        if wheels is not None:
            if not isinstance(wheels, list):
                return None
            for wheel in wheels:
                if not isinstance(wheel, dict) or not isinstance(wheel.get("url"), str):
                    return None
                urls.add(wheel["url"])
        packages.append({"name": name, "version": version, "urls": urls})
    return packages


def _byte_spans(text: str, spans: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if text.isascii():
        return tuple(spans)
    out: list[tuple[int, int]] = []
    for start, end in spans:
        out.append((len(text[:start].encode()), len(text[:end].encode())))
    return tuple(out)


def _uv_lock_version_spans(data: bytes) -> tuple[tuple[int, int], ...]:
    text = data.decode("utf-8")
    packages = _packages_from_doc(tomllib.loads(text))
    if packages is None:
        return ()
    walker = _Walker(_lex(text), packages)
    walker.parse_document()
    spans = _byte_spans(text, walker.spans)
    kept: list[tuple[int, int]] = []
    for start, end in spans:
        if not (0 <= start < end <= len(data)):
            continue
        piece = data[start:end].decode("ascii")
        if _pep440(piece):
            kept.append((start, end))
    return tuple(kept)


def _version_spans(path: Path, data: bytes) -> tuple[tuple[int, int], ...]:
    if path.name != "uv.lock":
        return ()
    try:
        return _uv_lock_version_spans(data)
    except (UnicodeError, tomllib.TOMLDecodeError, _LockParseError, ValueError):
        return ()


def _public_addresses(data: bytes, spans: tuple[tuple[int, int], ...]) -> list[str]:
    if spans:
        masked = bytearray(data)
        for start, end in spans:
            masked[start:end] = b" " * (end - start)
        data = bytes(masked)
    found: set[str] = set()
    for match in _IPV4.finditer(data):
        address = match.group().decode("ascii")
        if _public(address):
            found.add(address)
    return sorted(found)


def scan_build_context(root: Path) -> None:
    """Raise ContextRejected on a secret pattern or a public IPv4 literal."""
    root = Path(root)
    if not root.is_dir():
        raise ContextRejected(f"staged context is not a directory: {root}")
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            if path.is_symlink():
                raise ContextRejected(f"refusing symlink in context: {path.relative_to(root)}")
            continue
        data = path.read_bytes()
        rel = path.relative_to(root).as_posix()
        if _SECRET.search(data):
            raise ContextRejected(f"refusing context file {rel}")
        found = _public_addresses(data, _version_spans(path, data))
        if found:
            raise ContextRejected(
                f"refusing public address in {rel}: {', '.join(found)}"
            )


def main(argv: list[str]) -> int:
    """Scan one staged root. ``argv`` is ``sys.argv[1:]`` (the path only)."""
    if len(argv) != 1:
        sys.stderr.write("usage: image_context.py <staged-root>\n")
        return 2
    try:
        scan_build_context(Path(argv[0]))
    except ContextRejected as exc:
        sys.stderr.write(str(exc) + "\n")
        return 1
    except OSError as exc:
        sys.stderr.write(f"refusing context: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
