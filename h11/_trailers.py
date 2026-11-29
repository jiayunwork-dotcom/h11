# Support for limiting and filtering the trailing header fields that may
# appear at the end of a chunked message (RFC 7230 section 4.1.2).
#
# The same TrailerPolicy is enforced in both directions: when trailers are
# received from the peer (violations become RemoteProtocolError) and when we
# are asked to send them (violations stay LocalProtocolError). To make sure
# the two paths cannot drift, the actual checking lives in one place: the
# _TrailerValidator below, which a ChunkedReader/ChunkedWriter drives one
# field at a time.

from dataclasses import dataclass
from typing import FrozenSet, Iterable, Tuple

from ._util import LocalProtocolError

__all__ = ["DEFAULT_FORBIDDEN_TRAILER_NAMES", "TrailerPolicy"]


# These fields carry framing/routing meaning for the message as a whole, so a
# recipient that treats a trailer copy like an ordinary header field could be
# tricked into bypassing checks performed on the actual header section. RFC
# 7230 section 4.1.2 forbids them in trailers outright.
DEFAULT_FORBIDDEN_TRAILER_NAMES: FrozenSet[bytes] = frozenset(
    {
        b"content-length",
        b"transfer-encoding",
        b"host",
        b"connection",
        b"trailer",
        b"te",
        b"upgrade",
        b"authorization",
        b"proxy-authorization",
    }
)


@dataclass(frozen=True)
class TrailerPolicy:
    """Limits applied to the trailing header fields of a chunked message.

    A single policy object constrains both the trailers that
    :meth:`Connection.next_event` will accept from the peer and the trailers
    that :meth:`Connection.send` will emit; pass it to
    :class:`Connection` as ``trailer_policy``.

    Args:

        max_fields (int): Maximum number of trailing fields allowed in one
            message. A message whose trailer section contains exactly this
            many fields is accepted; one more is an error.

        max_bytes (int): Maximum total size, in bytes, of the trailing
            fields. Each field contributes the length of its (normalized,
            lowercased) name plus the length of its value -- separators,
            whitespace and the trailing ``CRLF`` are not counted. A trailer
            section whose fields add up to exactly this many bytes is
            accepted; one byte more is an error.

        forbidden_names (frozenset of bytes): Field names that may never
            appear in a trailer section. Names are compared case
            insensitively against the lowercased byte strings; the default
            is :data:`DEFAULT_FORBIDDEN_TRAILER_NAMES`.

    """

    max_fields: int
    max_bytes: int
    forbidden_names: FrozenSet[bytes] = DEFAULT_FORBIDDEN_TRAILER_NAMES

    def __post_init__(self) -> None:
        if not isinstance(self.max_fields, int) or isinstance(self.max_fields, bool):
            raise TypeError("max_fields must be an integer")
        if not isinstance(self.max_bytes, int) or isinstance(self.max_bytes, bool):
            raise TypeError("max_bytes must be an integer")
        if self.max_fields < 0:
            raise ValueError("max_fields must be non-negative")
        if self.max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        normalized = frozenset(
            name.lower() if isinstance(name, bytes) else name
            for name in self.forbidden_names
        )
        for name in normalized:
            if not isinstance(name, bytes):
                raise TypeError("forbidden_names must contain byte strings")
        # Keep the shared default object's identity when no normalization is
        # needed; otherwise store the lowercased copy. The dataclass is
        # frozen, so this goes through object.__setattr__.
        if normalized != self.forbidden_names:
            object.__setattr__(self, "forbidden_names", normalized)

    def _validator(self) -> "_TrailerValidator":
        return _TrailerValidator(self)


class _TrailerValidator:
    """Incrementally enforces a :class:`TrailerPolicy`.

    One validator is used per trailer section. Fields are checked in the
    order they appear on the wire, so a violation is raised at the first
    offending field -- before that field (and, on the send side, before any
    trailer bytes at all) can be delivered.
    """

    def __init__(self, policy: TrailerPolicy) -> None:
        self._policy = policy
        self._fields = 0
        self._bytes = 0

    def check(self, name: bytes, value: bytes) -> None:
        # Parser/event normalization hands us lowercased names, but lower
        # again defensively so this stays correct regardless of the caller.
        name = name.lower()
        if name in self._policy.forbidden_names:
            raise LocalProtocolError(f"trailer field {name!r} is forbidden")
        if self._fields >= self._policy.max_fields:
            raise LocalProtocolError(
                "too many trailer fields (limit {})".format(self._policy.max_fields)
            )
        field_size = len(name) + len(value)
        if self._bytes + field_size > self._policy.max_bytes:
            raise LocalProtocolError(
                "trailer fields exceed max_bytes limit of {}".format(
                    self._policy.max_bytes
                )
            )
        self._fields += 1
        self._bytes += field_size

    def check_all(self, headers: Iterable[Tuple[bytes, bytes]]) -> None:
        for name, value in headers:
            self.check(name, value)

    def check_partial_line(self, line: bytes) -> None:
        """Bound the buffering of an in-progress trailer field.

        Called with the raw (not yet terminated) line currently held in the
        receive buffer. This never rejects a field whose completed name and
        value would fit the budget: the ": " separator and any not-yet-seen
        bytes are excluded from the size estimate. It only guarantees that a
        peer cannot make us buffer an unbounded amount of trailer data --
        unlike the old path, where the generic max_incomplete_event_size was
        the only backstop.
        """
        # A trailing CR is the first half of a CRLF split across feeds; it is
        # line framing, not field content, so it must not be counted.
        if line.endswith(b"\r"):
            line = line[:-1]
        sep = line.find(b":")
        if sep == -1:
            # No separator yet: we only have (part of) a field name, so every
            # buffered byte will eventually count towards the budget. An
            # empty buffer (or one that held only line-ending characters) is
            # the blank line that terminates the section, never a field.
            if not line:
                return
            effective_size = len(line)
        else:
            # Bytes past the colon are (part of) the value; the colon itself
            # and optional leading whitespace never count.
            value = line[sep + 1 :].lstrip(b" \t")
            effective_size = sep + len(value)
        if self._bytes + effective_size > self._policy.max_bytes:
            raise LocalProtocolError(
                "trailer fields exceed max_bytes limit of {}".format(
                    self._policy.max_bytes
                )
            )
