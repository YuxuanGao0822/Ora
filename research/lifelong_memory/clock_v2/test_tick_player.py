"""Exercise the installed C players with no simulator, rendering or policy."""

from collections import deque
from concurrent.futures import Future
import hashlib
import runpy
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ora.robot.yamctl import LinearChunkPlayback, TickChunkPlayback


BOUNDS = np.tile([-1., 1.], (14, 1))
START = np.zeros(14)
OFFSETS = (0, 2_000_000, 2_200_000, 10_000_000)


def knots(index):
    # Constant slope. First target has a 0.09375 s gripper ramp (47 ticks).
    targets = np.zeros((5, 14))
    targets[:, 0] = np.arange(index * 5, index * 5 + 5) / 128
    targets[:, 6] = 0.1
    return targets


def replay(offset, *, legacy=False, origin=0, chunks=8, stationary=False):
    cls = LinearChunkPlayback if legacy else TickChunkPlayback
    now = float(offset) if legacy else origin
    player = cls(1 / 30, BOUNDS, START, now)
    events, targets, phases = [], [], []
    sent = 0
    with patch('time.monotonic', return_value=float(offset)):
        for tick in range(47 + chunks * 84 + 3):
            if sent < chunks and not player.nq:
                hold = stationary and sent in (1, 2, 5)
                player.enqueue(sent + 1, knots(sent), player.last_time, stationary_arms=(hold, False))
                sent += 1
            if player.gate(now) == 1:
                break
            targets.append(player.sample(now).tobytes())
            if not legacy:
                phases.append((player.phase_num, player.phase_den))
            for identity, row, n, boundary in player.events:
                events.append((tick, int(identity), row, n, None if legacy else boundary - 3 * origin))
            player.events.clear()
            now += .002 if legacy else 1
    if len(events) != 6 * chunks or player.underflows != 1:
        raise AssertionError('Missing events or unexpected lookahead')
    return events, b''.join(targets), phases


def capture_ticks(events):
    # The station pre-captures the very first observation before the ramp.
    return [0] + [tick for tick, identity, row, _, _ in events if row == 0 and identity > 1]


class TickPlayerTest(unittest.TestCase):
    def test_fast_second_submit_keeps_velocity_prior(self):
        # Run the installed submit/_stream code without loading a renderer.
        from ora.playground import stations

        def job(identity, targets, stationary):
            return SimpleNamespace(identity=identity, knots=targets, stationary=stationary,
                                   started=Future(), done=Future())

        stub = SimpleNamespace(DaAbcStation=object, Job=job, canonical=np.copy,
                               base=None, CONTROL_DT=1 / 30)
        with patch.object(stations, '_native_abc_da', stub, create=True):
            Station = runpy.run_module('ora.playground.stations.abc_da')['DaAbcStation']

        for sampled in (False, True):
            with self.subTest(first_tick_processed=sampled):
                priors = []

                def plan(actions, anchor, seed, previous):
                    priors.append((seed, previous))
                    return knots(len(priors) - 1), (False, False)

                s = Station()
                s.lock, s._schedule = Lock(), hashlib.sha256()
                s.env = SimpleNamespace(get_state=START.copy)
                s.kin = SimpleNamespace(plan=plan, _fast=None)
                s.Playback, s.bounds, s.hold = TickChunkPlayback, BOUNDS, START
                s.jobs, s.pending = {}, deque()
                s.fault = s.engine = s.tail = s.prev = s.idle_since = None
                s.observation_phase = s.observation_token = None
                s.had_started = False
                s.underflows = s.last_identity = s.physics_tick = 0
                s.anchor20 = np.zeros(20)
                s._copy = lambda: s.physics_tick
                tape = np.zeros((5, 20))
                first = s.submit(tape)
                if sampled:
                    s._stream(0)
                    s.physics_tick = 1
                second = s.submit(tape)
                self.assertEqual(first.started.result(timeout=0), 0)
                self.assertFalse(second.started.done())
                self.assertIsNone(priors[0][1])
                np.testing.assert_array_equal(priors[1][0], knots(0)[-1])
                np.testing.assert_array_equal(priors[1][1], knots(0)[-2])

    def test_offsets_and_large_tick_origins(self):
        for held in (False, True):
            reference = replay(0, stationary=held)
            for offset in OFFSETS:
                with self.subTest(stationary=held, offset=offset):
                    self.assertEqual(replay(offset, stationary=held), reference)
                    # Stronger than a mocked wall clock. Also translate every
                    # playback timestamp, including beyond double's integer precision.
                    for start in (offset * 500, 2**53 + 7):
                        self.assertEqual(replay(offset, origin=start, stationary=held), reference)
            print('clock_v2', 'stationary', held, 'events', len(reference[0]),
                  'capture_ticks', capture_ticks(reference[0]),
                  'targets_sha256', hashlib.sha256(reference[1]).hexdigest())

    def test_exact_phase_and_velocity_through_chunk_boundaries(self):
        events, commands, phases = replay(0)
        self.assertEqual(events, [
            (47 + (50 * j + 2) // 3, i + 1, row, 5, 3 * 47 + 50 * j)
            for i in range(8) for row in range(6) for j in [5 * i + row]
        ])
        positions = np.frombuffer(commands, dtype=np.float64).reshape(-1, 14)
        for tick in range(47, len(positions) - 1):
            j, phase = divmod(3 * (tick - 47), 50)
            self.assertEqual(phases[tick], (phase, 50))
            self.assertEqual(positions[tick, 0], (j + phase / 50) / 128)
        self.assertEqual(positions[-1, 0], 40 / 128)
        self.assertEqual(capture_ticks(events), [0, 131, 214, 297, 381, 464, 547, 631])

    def test_historical_grid_positive_control(self):
        old, high = [capture_ticks(replay(offset, legacy=True)[0]) for offset in OFFSETS[1:3]]
        self.assertEqual(old[:4], [0, 131, 214, 297])
        self.assertEqual(high[:4], [0, 131, 214, 298])
        print('clock_v1_legacy', old, 'clock_v1_high_epoch', high)

    def test_long_horizon_control_schedule(self):
        # 2,304 chunks at five rows each. No growth of phase error.
        n = 2304
        p = TickChunkPlayback(1 / 30, BOUNDS, START, 0)
        targets = knots(0)
        sent = 0
        captures = []
        for tick in range(47 + n * 250 // 3 + 1):
            if sent < n and not p.nq:
                sent += 1
                p.enqueue(sent, targets, p.last_time)
            p.sample(tick)
            if p.events:
                for identity, row, _, boundary in p.events:
                    self.assertEqual(boundary, 3 * 47 + 50 * ((identity - 1) * 5 + row))
                    self.assertEqual(tick, (boundary + 2) // 3)
                    if row == 0:
                        captures.append(tick)
                p.events.clear()
        self.assertEqual(len(captures), n)
        self.assertEqual(p.gate(tick + 1), 1)
        self.assertEqual(p.underflows, 1)

    def test_gate_and_delayed_successor(self):
        p = TickChunkPlayback(1 / 30, BOUNDS, START, 0)
        p.enqueue(1, knots(0), 0)
        for tick in range(114):
            self.assertEqual(p.gate(tick), 0)
            p.sample(tick)
        self.assertEqual(p.gate(114), 2)
        self.assertEqual(p.gate(114), 2)
        self.assertEqual(p.last_time, 113)
        p.enqueue(2, knots(1), p.last_time)
        self.assertEqual(p.gate(114), 0)
        p.sample(114)
        self.assertEqual(p.underflows, 0)
        self.assertEqual((p.phase_num, p.phase_den), (1, 50))

    def test_recovery_and_invalid_inputs(self):
        p = TickChunkPlayback(1 / 30, BOUNDS, START, 0, recovery=True)
        with self.assertRaises(TypeError):
            p.sample(2_200_000.0)
        with self.assertRaises(ValueError):
            p.gate(2**63)
        with self.assertRaises(ValueError):
            TickChunkPlayback(1 / 29, BOUNDS, START, 0)
        p.enqueue(1, knots(0), 0)
        for tick in range(18):
            p.sample(tick)
        self.assertEqual(list(p.events), [(1, 0, 5, 50)])
        self.assertEqual((p.phase_num, p.phase_den), (1, 50))
        with self.assertRaises(ValueError):
            p.sample(16)
        with self.assertRaises(ValueError):
            p.enqueue(1, knots(1), 17)


if __name__ == '__main__':
    unittest.main()
