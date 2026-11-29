from typing import List

import pytest

from .._connection import Connection, NEED_DATA, PAUSED
from .._events import Data, EndOfMessage, Request, Response
from .._readers import ChunkedReader
from .._receivebuffer import ReceiveBuffer
from .._state import CLIENT, DONE, ERROR, SERVER
from .._trailers import DEFAULT_FORBIDDEN_TRAILER_NAMES, TrailerPolicy
from .._util import LocalProtocolError, RemoteProtocolError
from .._writers import ChunkedWriter
from .helpers import ConnectionPair, get_all_events

# ---------------------------------------------------------------------------
# TrailerPolicy construction
# ---------------------------------------------------------------------------


def test_trailer_policy_defaults() -> None:
    p = TrailerPolicy(max_fields=10, max_bytes=100)
    assert p.max_fields == 10
    assert p.max_bytes == 100
    assert p.forbidden_names is DEFAULT_FORBIDDEN_TRAILER_NAMES
    # The fixed forbidden set required by the feature:
    assert p.forbidden_names == frozenset(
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


def test_trailer_policy_is_frozen() -> None:
    p = TrailerPolicy(max_fields=1, max_bytes=2)
    with pytest.raises(Exception):
        p.max_fields = 5  # type: ignore[misc]


def test_trailer_policy_forbidden_names_normalized() -> None:
    # Mixed-case / non-canonical names are lowercased, so comparisons are
    # case-insensitive.
    p = TrailerPolicy(
        max_fields=10, max_bytes=100, forbidden_names=frozenset({b"X-Custom"})
    )
    assert p.forbidden_names == frozenset({b"x-custom"})


def test_trailer_policy_rejects_bad_arguments() -> None:
    with pytest.raises(TypeError):
        TrailerPolicy(max_fields="10", max_bytes=100)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TrailerPolicy(max_fields=10, max_bytes=None)  # type: ignore[arg-type]
    # bool is a subtype of int, but is not a meaningful limit.
    with pytest.raises(TypeError):
        TrailerPolicy(max_fields=True, max_bytes=100)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TrailerPolicy(max_fields=-1, max_bytes=100)
    with pytest.raises(ValueError):
        TrailerPolicy(max_fields=10, max_bytes=-1)
    with pytest.raises(TypeError):
        TrailerPolicy(
            max_fields=10,
            max_bytes=100,
            forbidden_names=frozenset({"not-bytes"}),  # type: ignore[arg-type]
        )


def test_connection_rejects_non_policy() -> None:
    with pytest.raises(TypeError):
        Connection(SERVER, trailer_policy={"max_fields": 1})  # type: ignore[arg-type]
    # None is explicitly fine and preserves old behavior.
    Connection(SERVER, trailer_policy=None)


# ---------------------------------------------------------------------------
# ChunkedReader: policy enforcement on the receive path
# ---------------------------------------------------------------------------


def _normalize_data(events):
    # Collapses the event stream down to payload content plus EndOfMessage,
    # ignoring chunk boundary markers. Those markers depend on how the wire
    # bytes are split across feeds (a chunk header consumed in an earlier
    # call makes the first Data carry chunk_start=False), so they cannot be
    # compared across different feeding patterns.
    out = []
    for event in events:
        if type(event) is Data:
            event = Data(data=bytes(event.data))
        if out and type(out[-1]) is type(event) is Data:
            out[-1] = Data(data=out[-1].data + event.data)
        else:
            out.append(event)
    return out


def _run_chunked_reader(data: bytes, policy):
    # Feed one byte at a time, so every possible split of the wire bytes is
    # exercised across the run as a whole.
    reader = ChunkedReader(policy)
    buf = ReceiveBuffer()
    events = []
    for i in range(len(data)):
        buf += data[i : i + 1]
        while True:
            event = reader(buf)
            if event is None:
                break
            events.append(event)
            if type(event) is EndOfMessage:
                return _normalize_data(events)
    return _normalize_data(events)


def _run_chunked_reader_whole(data: bytes, policy):
    reader = ChunkedReader(policy)
    buf = ReceiveBuffer()
    buf += data
    events = []
    while True:
        event = reader(buf)
        if event is None:
            break
        events.append(event)
        if type(event) is EndOfMessage:
            break
    return _normalize_data(events)


def test_chunked_reader_without_policy_unchanged() -> None:
    data = b"0\r\nSome: header\r\n\r\n"
    # Default constructor and explicit None behave identically, and match
    # the historical no-policy output.
    assert _run_chunked_reader_whole(data, None) == [
        EndOfMessage(headers=[("Some", "header")])
    ]
    assert _run_chunked_reader(data, None) == [
        EndOfMessage(headers=[("Some", "header")])
    ]


def _run_chunked_reader_whole_raw(data: bytes, policy):
    # No normalization: whole-buffer feeding exposes the real chunk boundary
    # markers and event shape.
    reader = ChunkedReader(policy)
    buf = ReceiveBuffer()
    buf += data
    events = []
    while True:
        event = reader(buf)
        if event is None:
            break
        events.append(event)
        if type(event) is EndOfMessage:
            break
    return events


def test_chunked_reader_legal_trailer_unchanged_event_shape() -> None:
    data = (
        b"5\r\nhello\r\n" b"0; some=extension\r\n" b"Etag: ab\r\n" b"X-Ok: yes\r\n\r\n"
    )
    policy = TrailerPolicy(max_fields=5, max_bytes=100)
    # Whole-buffer feeding preserves the chunk boundary markers, and the
    # EndOfMessage keeps the ordinary (name, value) event shape.
    assert _run_chunked_reader_whole_raw(data, policy) == [
        Data(data=b"hello", chunk_start=True, chunk_end=True),
        EndOfMessage(headers=[("Etag", "ab"), ("X-Ok", "yes")]),
    ]
    # Arbitrary splitting of the wire bytes must yield the same payload and
    # trailers (the chunk markers are feed-dependent, so they are normalized
    # away in the comparison).
    assert _run_chunked_reader(data, policy) == [
        Data(data=b"hello"),
        EndOfMessage(headers=[("Etag", "ab"), ("X-Ok", "yes")]),
    ]


def test_chunked_reader_empty_trailer() -> None:
    policy = TrailerPolicy(max_fields=0, max_bytes=0)
    assert _run_chunked_reader_whole(b"0\r\n\r\n", policy) == [EndOfMessage()]
    assert _run_chunked_reader(b"0\r\n\r\n", policy) == [EndOfMessage()]


@pytest.mark.parametrize(
    "name",
    sorted(DEFAULT_FORBIDDEN_TRAILER_NAMES),
)
def test_chunked_reader_forbidden_names(name: bytes) -> None:
    policy = TrailerPolicy(max_fields=100, max_bytes=10_000)
    data = b"0\r\n" + name + b": value\r\n\r\n"
    with pytest.raises(LocalProtocolError):
        _run_chunked_reader_whole(data, policy)
    # Same result no matter how the bytes are split up.
    with pytest.raises(LocalProtocolError):
        _run_chunked_reader(data, policy)


def test_chunked_reader_forbidden_name_case_insensitive() -> None:
    policy = TrailerPolicy(max_fields=100, max_bytes=10_000)
    data = b"0\r\nHoSt: example.com\r\n\r\n"
    with pytest.raises(LocalProtocolError):
        _run_chunked_reader(data, policy)


def test_chunked_reader_forbidden_field_not_delivered() -> None:
    policy = TrailerPolicy(max_fields=100, max_bytes=10_000)
    reader = ChunkedReader(policy)
    buf = ReceiveBuffer()
    # A legal field followed by a forbidden one. The reader must never emit
    # an EndOfMessage, and the legal field alone must not leak out either.
    buf += b"0\r\nEtag: ok\r\nContent-Length: 3\r\n\r\n"
    delivered = []
    with pytest.raises(LocalProtocolError):
        while True:
            event = reader(buf)
            if event is None:
                break
            assert type(event) is not EndOfMessage
            delivered.append(event)
    assert delivered == []


def test_chunked_reader_max_fields_boundary() -> None:
    # Exactly max_fields fields are accepted; one more is rejected.
    accepted = b"0\r\na: 1\r\nb: 2\r\n\r\n"
    rejected = b"0\r\na: 1\r\nb: 2\r\nc: 3\r\n\r\n"
    policy = TrailerPolicy(max_fields=2, max_bytes=10_000)
    assert _run_chunked_reader(accepted, policy) == [
        EndOfMessage(headers=[("a", "1"), ("b", "2")])
    ]
    with pytest.raises(LocalProtocolError):
        _run_chunked_reader(rejected, policy)


def test_chunked_reader_max_bytes_boundary() -> None:
    # Fields: "a"(1)+"1"(1) = 2, "bb"(2)+"22"(2) = 4; total 6.
    data = b"0\r\na: 1\r\nbb: 22\r\n\r\n"
    # Exactly at the limit: accepted.
    assert _run_chunked_reader(data, TrailerPolicy(max_fields=10, max_bytes=6)) == [
        EndOfMessage(headers=[("a", "1"), ("bb", "22")])
    ]
    # One byte under the limit: rejected.
    with pytest.raises(LocalProtocolError):
        _run_chunked_reader(data, TrailerPolicy(max_fields=10, max_bytes=5))


def test_chunked_reader_max_bytes_counts_name_plus_value_only() -> None:
    # Wire overhead (": ", CRLF, and the obs-fold joining space as framing)
    # must not distort the count. The folded value is "ab cd" (5 bytes), so
    # with name "etag" (4 bytes) the field total is 9.
    data = b"0\r\nEtag: ab\r\n  cd\r\n\r\n"
    assert _run_chunked_reader(data, TrailerPolicy(max_fields=10, max_bytes=9)) == [
        EndOfMessage(headers=[("Etag", "ab cd")])
    ]
    # One byte under the real total is rejected, proving the folded space
    # counts as value content rather than being silently ignored.
    with pytest.raises(LocalProtocolError):
        _run_chunked_reader(data, TrailerPolicy(max_fields=10, max_bytes=8))


def test_chunked_reader_bare_lf_supported() -> None:
    # The chunk framing itself still requires CRLF, but the trailer section
    # historically accepted bare-LF line endings (via maybe_extract_lines),
    # and the policy path must keep doing so.
    policy = TrailerPolicy(max_fields=10, max_bytes=100)
    data = b"0\r\nEtag: ab\n\n"
    assert _run_chunked_reader(data, policy) == [EndOfMessage(headers=[("Etag", "ab")])]
    # Forbidden fields over bare-LF framing are still caught.
    bad = b"0\r\nconnection: keep-alive\n\n"
    with pytest.raises(LocalProtocolError):
        _run_chunked_reader(bad, policy)


def test_chunked_reader_continuation_line_at_start() -> None:
    policy = TrailerPolicy(max_fields=10, max_bytes=100)
    with pytest.raises(LocalProtocolError):
        _run_chunked_reader(b"0\r\n  bogus\r\n\r\n", policy)


def test_chunked_reader_buffering_capped_by_max_bytes() -> None:
    # A single trailer field that never finishes must not be allowed to
    # buffer without limit. max_incomplete_event_size is deliberately huge
    # so the policy's own cap is what trips, not the generic backstop.
    policy = TrailerPolicy(max_fields=10, max_bytes=20)
    reader = ChunkedReader(policy)
    buf = ReceiveBuffer()
    buf += b"0\r\nBig: "
    assert reader(buf) is None
    largest_seen = len(buf)
    with pytest.raises(LocalProtocolError):
        for _ in range(50):
            buf += b"a" * 10
            reader(buf)
            largest_seen = max(largest_seen, len(buf))
    # The buffer stayed bounded by the policy cap plus the constant ": "
    # overhead and one in-flight feed -- it never accumulated the full 500
    # bytes, proving growth is capped rather than merely delayed.
    assert largest_seen <= policy.max_bytes + 2 + 10


def test_chunked_reader_legal_long_field_under_cap() -> None:
    # A field whose raw line briefly exceeds max_bytes because of the ": "
    # separator and CRLF is still accepted as long as name+value fit.
    value = b"v" * 17  # "big"(3) + 17 = 20
    data = b"0\r\nbig: " + value + b"\r\n\r\n"
    policy = TrailerPolicy(max_fields=10, max_bytes=20)
    assert _run_chunked_reader(data, policy) == [
        EndOfMessage(headers=[("big", value.decode())])
    ]


# ---------------------------------------------------------------------------
# ChunkedWriter: the same policy on the send path
# ---------------------------------------------------------------------------


def _dowrite(writer, event):
    chunks = []
    writer(event, chunks.append)
    return b"".join(chunks)


def test_chunked_writer_without_policy_unchanged() -> None:
    writer = ChunkedWriter()
    assert (
        _dowrite(writer, EndOfMessage(headers=[("Etag", "asdf"), ("a", "b")]))
        == b"0\r\nEtag: asdf\r\na: b\r\n\r\n"
    )


def test_chunked_writer_legal_trailer() -> None:
    policy = TrailerPolicy(max_fields=2, max_bytes=8)
    writer = ChunkedWriter(policy)
    assert (
        _dowrite(writer, EndOfMessage(headers=[("Etag", "ab"), ("x", "y")]))
        == b"0\r\nEtag: ab\r\nx: y\r\n\r\n"
    )


def test_chunked_writer_policy_violation_writes_nothing() -> None:
    policy = TrailerPolicy(max_fields=10, max_bytes=100)
    writer = ChunkedWriter(policy)
    captured: List[bytes] = []
    with pytest.raises(LocalProtocolError):
        writer(EndOfMessage(headers=[("Host", "example.com")]), captured.append)
    # Not even the "0\r\n" last-chunk marker may escape before the error.
    assert captured == []


def test_chunked_writer_enforces_count_and_bytes() -> None:
    with pytest.raises(LocalProtocolError):
        _dowrite(
            ChunkedWriter(TrailerPolicy(max_fields=1, max_bytes=100)),
            EndOfMessage(headers=[("a", "1"), ("b", "2")]),
        )
    with pytest.raises(LocalProtocolError):
        _dowrite(
            ChunkedWriter(TrailerPolicy(max_fields=10, max_bytes=3)),
            EndOfMessage(headers=[("abcd", "x")]),
        )
    # Exactly at the limit passes.
    assert (
        _dowrite(
            ChunkedWriter(TrailerPolicy(max_fields=10, max_bytes=5)),
            EndOfMessage(headers=[("abcd", "x")]),
        )
        == b"0\r\nabcd: x\r\n\r\n"
    )


# ---------------------------------------------------------------------------
# Connection-level integration
# ---------------------------------------------------------------------------


CHUNKED_REQUEST_HEAD = (
    b"POST / HTTP/1.1\r\n"
    b"Host: example.com\r\n"
    b"Transfer-Encoding: chunked\r\n\r\n"
)


def _server(policy=None, **kwargs):
    return Connection(SERVER, trailer_policy=policy, **kwargs)


def test_connection_no_policy_passes_forbidden_trailer() -> None:
    # Historical behavior: without a policy, trailers are delivered verbatim
    # even when they reuse a framing/routing header name.
    c = _server()
    c.receive_data(
        CHUNKED_REQUEST_HEAD + b"0\r\nContent-Length: 5\r\nHost: other\r\n\r\n"
    )
    events = get_all_events(c)
    assert events == [
        Request(
            method="POST",
            target="/",
            headers=[("Host", "example.com"), ("Transfer-Encoding", "chunked")],
        ),
        EndOfMessage(headers=[("Content-Length", "5"), ("Host", "other")]),
    ]


def test_connection_policy_rejects_forbidden_trailer_remote_error() -> None:
    policy = TrailerPolicy(max_fields=10, max_bytes=1000)
    c = _server(policy)
    c.receive_data(CHUNKED_REQUEST_HEAD + b"0\r\nConnection: keep-alive\r\n\r\n")
    # The request itself was fine and is delivered first.
    assert type(c.next_event()) is Request
    with pytest.raises(RemoteProtocolError) as excinfo:
        c.next_event()
    assert "connection" in str(excinfo.value)
    # No EndOfMessage was delivered and the peer is stuck in ERROR.
    assert c.their_state is ERROR
    with pytest.raises(RemoteProtocolError):
        c.next_event()
    # The local side can still be used to send an error response.
    c.send(Response(status_code=400, headers=[]))
    c.send(EndOfMessage())


def test_connection_policy_accepts_legal_trailer() -> None:
    policy = TrailerPolicy(max_fields=10, max_bytes=1000)
    c = _server(policy)
    c.receive_data(CHUNKED_REQUEST_HEAD + b"3\r\nabc\r\n0\r\nEtag: v\r\n\r\n")
    events = get_all_events(c)
    assert events == [
        Request(
            method="POST",
            target="/",
            headers=[("Host", "example.com"), ("Transfer-Encoding", "chunked")],
        ),
        Data(data=b"abc", chunk_start=True, chunk_end=True),
        EndOfMessage(headers=[("Etag", "v")]),
    ]
    assert c.their_state is DONE


def test_connection_policy_incremental_feeding() -> None:
    # Every split of a legal, multi-field trailer must produce the same
    # final events.
    wire = (
        CHUNKED_REQUEST_HEAD
        + b"5; ext=1\r\nhello\r\n0\r\nEtag: ab\r\nX-Ok: yes\r\n\r\n"
    )
    policy = TrailerPolicy(max_fields=5, max_bytes=100)
    c = _server(policy)
    for i in range(len(wire)):
        c.receive_data(wire[i : i + 1])
    events = get_all_events(c)
    assert events[-1] == EndOfMessage(headers=[("Etag", "ab"), ("X-Ok", "yes")])


def test_connection_policy_count_and_byte_limits() -> None:
    # Field count: two fields, limit one.
    c = _server(TrailerPolicy(max_fields=1, max_bytes=1000))
    c.receive_data(CHUNKED_REQUEST_HEAD + b"0\r\na: 1\r\nb: 2\r\n\r\n")
    assert type(c.next_event()) is Request
    with pytest.raises(RemoteProtocolError):
        c.next_event()

    # Byte budget: name+value totals 6, limit 5.
    c = _server(TrailerPolicy(max_fields=10, max_bytes=5))
    c.receive_data(CHUNKED_REQUEST_HEAD + b"0\r\na: 1\r\nbb: 22\r\n\r\n")
    assert type(c.next_event()) is Request
    with pytest.raises(RemoteProtocolError):
        c.next_event()

    # Exactly at the byte budget is fine.
    c = _server(TrailerPolicy(max_fields=10, max_bytes=6))
    c.receive_data(CHUNKED_REQUEST_HEAD + b"0\r\na: 1\r\nbb: 22\r\n\r\n")
    assert get_all_events(c)[-1] == EndOfMessage(headers=[("a", "1"), ("bb", "22")])


def test_connection_trailer_error_does_not_roll_back_complete_request() -> None:
    policy = TrailerPolicy(max_fields=10, max_bytes=1000)
    c = _server(policy)
    # First request complete and valid; second pipelined request carries a
    # bad trailer.
    c.receive_data(
        CHUNKED_REQUEST_HEAD
        + b"0\r\n\r\n"
        + b"POST /2 HTTP/1.1\r\nHost: example.com\r\nTransfer-Encoding: chunked\r\n\r\n"
        + b"0\r\nHost: smuggled\r\n\r\n"
    )
    first = get_all_events(c)
    assert first == [
        Request(
            method="POST",
            target="/",
            headers=[("Host", "example.com"), ("Transfer-Encoding", "chunked")],
        ),
        EndOfMessage(),
    ]
    # PAUSED while the first cycle is unfinished; the pipelined bytes are
    # not parsed.
    assert c.next_event() is PAUSED
    # Finish the first cycle and start the next one.
    c.send(Response(status_code=200, headers=[]))
    c.send(EndOfMessage())
    c.start_next_cycle()
    # The second request line is delivered, and only then does its bad
    # trailer put the connection into ERROR.
    assert type(c.next_event()) is Request
    with pytest.raises(RemoteProtocolError):
        c.next_event()
    assert c.their_state is ERROR


def test_connection_send_and_receive_share_policy() -> None:
    policy = TrailerPolicy(max_fields=2, max_bytes=20)
    pair = ConnectionPair()
    # Replace the pair's plain connections with policy-bearing ones while
    # keeping the helper's bookkeeping.
    pair.conn[CLIENT] = Connection(CLIENT, trailer_policy=policy)
    pair.conn[SERVER] = Connection(SERVER, trailer_policy=policy)

    pair.send(
        CLIENT,
        Request(
            method="POST",
            target="/",
            headers=[("Host", "example.com"), ("Transfer-Encoding", "chunked")],
        ),
    )
    # The receive side marks chunk boundaries on emitted Data events; give
    # the expected event explicitly rather than matching the send event.
    pair.send(
        CLIENT,
        Data(data=b"abc"),
        expect=[Data(data=b"abc", chunk_start=True, chunk_end=True)],
    )
    # Legal trailers round-trip through both policy-enforcing connections.
    pair.send(CLIENT, EndOfMessage(headers=[("Etag", "ab")]))

    pair.send(
        SERVER,
        Response(status_code=200, headers=[("Transfer-Encoding", "chunked")]),
    )
    pair.send(SERVER, EndOfMessage(headers=[("Etag", "cd")]))


def test_connection_local_forbidden_send_is_local_error() -> None:
    # A local attempt to emit a forbidden trailer fails locally
    # (LocalProtocolError), before any trailer bytes are emitted, and leaves
    # our side in ERROR -- even though the same field would only ever be a
    # RemoteProtocolError when received from a peer.
    policy = TrailerPolicy(max_fields=10, max_bytes=100)
    c = Connection(CLIENT, trailer_policy=policy)
    c.send(
        Request(
            method="POST",
            target="/",
            headers=[("Host", "example.com"), ("Transfer-Encoding", "chunked")],
        )
    )
    with pytest.raises(LocalProtocolError):
        c.send(EndOfMessage(headers=[("Authorization", "x")]))
    assert c.our_state is ERROR


def test_connection_send_failure_emits_no_trailer_bytes() -> None:
    policy = TrailerPolicy(max_fields=10, max_bytes=100)
    c = Connection(CLIENT, trailer_policy=policy)
    c.send(
        Request(
            method="POST",
            target="/",
            headers=[("Host", "example.com"), ("Transfer-Encoding", "chunked")],
        )
    )
    # Intercept at the passthrough layer: nothing should be appended for a
    # rejected EndOfMessage (not even the "0\r\n" last-chunk marker).
    with pytest.raises(LocalProtocolError):
        c.send_with_data_passthrough(EndOfMessage(headers=[("Te", "trailers")]))
    assert c.our_state is ERROR
