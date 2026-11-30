Add a ``request_head_timeout`` keyword argument (with a companion
``clock`` callable, defaulting to :func:`time.monotonic`) to server-side
``h11.Connection`` objects. It bounds the wall-clock time between the
arrival of the first byte of a request line and the last byte of the blank
line that terminates the header section; a head that takes exactly the
configured number of seconds is still accepted. An overrun makes
``next_event()`` raise ``RemoteProtocolError`` with an
``error_status_hint`` of 408 and moves the peer into the ``ERROR`` state.
Only ``None`` or finite positive numbers are accepted, booleans and
non-``None`` timeouts on client connections raise ``ValueError``. Message
bodies, chunked trailer fields and post-switch ``trailing_data`` are not
timed, and pipelined bytes keep their original arrival times across
``PAUSED``/``start_next_cycle()`` boundaries.
