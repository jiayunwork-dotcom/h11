Add ``h11.TrailerPolicy`` and a ``trailer_policy`` argument to
``h11.Connection`` for constraining the trailing header fields of chunked
messages. The same policy limits both trailers received from the peer
(violations raise ``RemoteProtocolError`` and do not deliver the
``EndOfMessage``) and trailers sent locally (violations raise
``LocalProtocolError`` before any trailer bytes are written). It bounds the
number of fields, the total name+value byte size, and rejects a fixed set of
forbidden names (``content-length``, ``transfer-encoding``, ``host``,
``connection``, ``trailer``, ``te``, ``upgrade``, ``authorization`` and
``proxy-authorization``). Without a ``trailer_policy``, trailer handling is
unchanged.
