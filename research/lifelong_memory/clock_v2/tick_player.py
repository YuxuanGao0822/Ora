# Appended only to the clock_v2 copy of ora.robot.yamctl. The original
# playback API remains available to reference tests in that same build.
import operator as _operator


class _TickEvent(C.Structure):
    _fields_ = [('identity', C.c_int64), ('row', _I), ('count', _I), ('time', C.c_int64)]


class _TickState(C.Structure):
    _fields_ = [
        ('last_time', C.c_int64), ('last_identity', C.c_int64),
        ('active_identity', C.c_int64), ('deadline', C.c_int64),
        ('phase_num', C.c_int64), ('phase_den', C.c_int64),
        ('row', _I), ('active_rows', _I), ('started_once', _I),
        ('underflows', _I), ('nq', _I), ('nev', _I), ('ev', _TickEvent * MAXEV),
    ]


def _tick_api():
    lib = _library()
    t = C.c_int64
    for name, args in (
        ('yc_tick_state_size', []),
        ('yc_tick_size', []),
        ('yc_tick_init', [_P, _P, _P, t, _I]),
        ('yc_tick_enqueue', [_P, t, _P, _I, t, _I, _I]),
        ('yc_tick_sample', [_P, t, _P]),
        ('yc_tick_gate', [_P, t]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = _I, args
    if lib.yc_tick_state_size() != C.sizeof(_TickState) or lib.yc_tick_size() < C.sizeof(_TickState):
        raise RuntimeError('Incompatible clock_v2 playback ABI')
    return lib


def _tick_int(x):
    if isinstance(x, (bool, np.bool_)):
        raise TypeError('A boolean is not a clock tick or chunk ID')
    value = _operator.index(x)
    if not 0 <= value < 2 ** 63:
        raise ValueError('Expected nonnegative signed int64')
    return value


class TickChunkPlayback:
    """500 Hz lockstep only. All API times are integer physics ticks.

    Each event is (chunk_id, row, count, boundary_thirds). Its final field
    uses thirds of a tick and preserves the exact rational control boundary.
    The caller captures on the first tick at or after this boundary.
    """

    def __init__(self, period, bounds, start, now, *, recovery=False, speed=1.0):
        if period != 1 / 30 or speed != 1:
            raise ValueError('clock_v2 requires exactly 30 Hz at unit speed')
        lib = self._lib = _tick_api()
        # C owns the private tail. Use an aligned, Python-owned buffer and
        # expose just the state prefix to avoid per-step status calls.
        self._storage = (C.c_int64 * ((lib.yc_tick_size() + 7) // 8))()
        self._ptr = C.addressof(self._storage)
        self._p = _TickState.from_buffer(self._storage)
        b = _f64(bounds, (NJ, 2))
        a = _f64(start, (NJ,))
        _check(lib.yc_tick_init(self._ptr, b.ctypes.data, a.ctypes.data, _tick_int(now), bool(recovery)))
        self.events, self._out = _Events(self._p), a.copy()

    def enqueue(self, identity, targets, ready_at, *, stationary_arms=(False, False)):
        t = _f64(targets)
        if t.ndim != 2 or t.shape[1] != NJ or not 2 <= len(t) <= MAXR:
            raise ValueError(_ERRORS[12])
        arms = np.asarray(stationary_arms)
        if arms.shape != (2,) or arms.dtype != np.bool_:
            raise ValueError(_ERRORS[16])
        _check(self._lib.yc_tick_enqueue(self._ptr, _tick_int(identity), t.ctypes.data, len(t),
                                         _tick_int(ready_at), int(arms[0]), int(arms[1])))

    def sample(self, now):
        _check(self._lib.yc_tick_sample(self._ptr, _tick_int(now), self._out.ctypes.data))
        return self._out.copy()

    def gate(self, now):
        rc = self._lib.yc_tick_gate(self._ptr, _tick_int(now))
        if rc < 0:
            _check(-rc)
        return rc

    position = property(lambda s: s._out.copy())
    row = property(lambda s: s._p.row)
    underflows = property(lambda s: s._p.underflows)
    started_once = property(lambda s: bool(s._p.started_once))
    last_time = property(lambda s: s._p.last_time)
    last_identity = property(lambda s: s._p.last_identity)
    nq = property(lambda s: s._p.nq)
    active_rows = property(lambda s: s._p.active_rows)
    active_identity = property(lambda s: s._p.active_identity or None)
    phase_num = property(lambda s: s._p.phase_num)
    phase_den = property(lambda s: s._p.phase_den)
    deadline_thirds = property(lambda s: s._p.deadline if s._p.active_identity else None)
