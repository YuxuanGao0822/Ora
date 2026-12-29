/* Appended only to the isolated simulator's yamctl.c.
 *
 * Keep the native IK, bounded bootstrap ramp and stationary-arm settle.
 * The lockstep player below has its own ABI. Absolute time and comparisons
 * are integers. A physics step is 3 units, a control interval is 50, and
 * the unit is 1/1500 s. Only elapsed time reaches the native shape functions.
 */
#include <stdint.h>

enum { TICK_UNITS = 3, ROW_UNITS = 50, UNITS_PER_SECOND = 1500 };

typedef struct {
    int64_t identity;
    int row, count;
    int64_t time;  /* exact boundary in thirds of a tick */
} TickEvent;

/* Public prefix mirrored in ctypes. */
typedef struct {
    int64_t last_time, last_identity, active_identity, deadline;
    int64_t phase_num, phase_den;
    int row, active_rows, started_once, underflows, nq, nev;
    TickEvent ev[MAXEV];
} TickState;

typedef struct {
    int64_t identity, ready;
    int n, arms[2];
    double t[MAXR][NJ];
} TickChunk;

typedef struct {
    TickState state;
    TickChunk active, pending;
    double bounds[NJ][2], position[NJ], a[NJ], b[NJ];
    int has_segment, connected, blending, held[2];
    int64_t segment_start, blend_start, ramp_ticks, hold_start[2];
    Ramp ramp;
    Stop stops[2];
} TickPlayer;

int yc_tick_size(void) { return sizeof(TickPlayer); }
int yc_tick_state_size(void) { return sizeof(TickState); }

/* Keep headroom for the multiplication and the successor deadline. */
static int valid_tick(int64_t tick) { return tick >= 0 && tick <= INT64_MAX / 6; }

int yc_tick_init(TickPlayer *p, const double *bounds, const double *start, int64_t tick, int recovery) {
    if (!valid_tick(tick)) return P_TIME;
    if (!all_finite(start, NJ)) return P_TARGETS;
    memset(p, 0, sizeof *p);
    memcpy(p->bounds, bounds, sizeof p->bounds);
    memcpy(p->position, start, sizeof p->position);
    for (int i = 0; i < NJ; ++i)
        if (!(p->bounds[i][0] <= p->bounds[i][1])) return P_BOUNDS;
    p->state.last_time = tick;
    p->state.started_once = recovery;
    p->state.phase_den = 1;
    return OK;
}

int yc_tick_enqueue(TickPlayer *p, int64_t identity, const double *targets, int n,
                    int64_t ready_tick, int left, int right) {
    TickState *s = &p->state;
    if (identity <= s->last_identity) return P_IDENT;
    if (!valid_tick(ready_tick)) return P_READY;
    if (left && right) return P_ARMS;
    if (s->nq) return P_OVERFLOW;
    if (n < 2 || n > MAXR || !all_finite(targets, n * NJ)) return P_TARGETS;
    for (int j = 0; j < n * NJ; ++j) {
        const double *lim = p->bounds[j % NJ];
        if (targets[j] < lim[0] - 1e-9 || targets[j] > lim[1] + 1e-9) return P_BOUNDS;
    }
    TickChunk *c = &p->pending;
    c->identity = s->last_identity = identity;
    c->ready = TICK_UNITS * ready_tick;
    c->n = n;
    c->arms[0] = !!left;
    c->arms[1] = !!right;
    memcpy(c->t, targets, n * sizeof c->t[0]);
    s->nq = 1;
    return OK;
}

int yc_tick_gate(const TickPlayer *p, int64_t tick) {
    const TickState *s = &p->state;
    if (!valid_tick(tick) || tick < s->last_time) return -P_TIME;
    if (s->nq) return 0;
    if (!s->active_identity) return 1;
    /* Wait before the first sample that would require a missing knot. */
    int64_t first_missing = s->deadline + (int64_t)(s->active_rows - 2 - s->row) * ROW_UNITS;
    return TICK_UNITS * tick >= first_missing && TICK_UNITS * tick >= s->deadline ? 2 : 0;
}

static int tick_event(TickPlayer *p, int64_t boundary) {
    TickState *s = &p->state;
    if (s->nev >= MAXEV) return P_EVENTS;
    s->ev[s->nev++] = (TickEvent){s->active_identity, s->row, s->active_rows, boundary};
    return OK;
}

static void tick_settle(const TickPlayer *p, int k, int64_t now, double *pos, double *vel) {
    double accel[6];
    stop_state(&p->stops[k], (double)(now - p->hold_start[k]) / UNITS_PER_SECOND,
               pos + ARM0[k], vel + ARM0[k], accel);
}

/* Evaluate a transition between stationary and moving arms at the exact
 * rational boundary. While held the arm follows the native bounded settle.
 */
static int tick_modes(TickPlayer *p, int64_t at, const int *arms, double *next_start) {
    double pos[NJ], vel[NJ] = {0};
    memcpy(pos, p->position, sizeof pos);
    if (p->has_segment) {
        int64_t width = p->state.deadline - p->segment_start;
        double f = clamp((double)(at - p->segment_start) / width, 0, 1);
        for (int j = 0; j < NJ; ++j) {
            double raw = p->a[j] + f * (p->b[j] - p->a[j]);
            pos[j] = clamp(raw, p->bounds[j][0], p->bounds[j][1]);
            if (at <= p->state.deadline && raw == pos[j])
                vel[j] = (p->b[j] - p->a[j]) / ((double)width / UNITS_PER_SECOND);
        }
    }
    for (int k = 0; k < 2; ++k) {
        int offset = ARM0[k];
        if (p->held[k] && !arms[k]) {
            tick_settle(p, k, at, pos, vel);
            if (next_start) memcpy(next_start + offset, pos + offset, 6 * sizeof(double));
        } else if (!p->held[k] && arms[k]) {
            int err = stop_init(&p->stops[k], pos + offset, vel + offset,
                                2.0 * ROW_UNITS / UNITS_PER_SECOND, 0.0, p->bounds + offset);
            if (err) return err;
            p->hold_start[k] = at;
        }
        p->held[k] = arms[k];
    }
    return OK;
}

static int tick_segment(TickPlayer *p, int64_t boundary) {
    TickState *s = &p->state;
    const TickChunk *c = &p->active;
    const int *arms = c->arms;
    double start[NJ], end[NJ];
    memcpy(start, c->t[s->row], sizeof start);
    p->connected = 0;
    if (s->row + 1 < c->n) {
        memcpy(end, c->t[s->row + 1], sizeof end);
    } else if (s->nq && p->pending.ready <= boundary) {
        memcpy(end, p->pending.t[0], sizeof end);
        arms = p->pending.arms;
        p->connected = 1;
    } else {
        /* Final interval with no successor. Match native extrapolation. */
        for (int i = 0; i < NJ; ++i) end[i] = start[i] + (start[i] - c->t[s->row - 1][i]);
        ++s->underflows;
    }
    int err = tick_modes(p, boundary, arms, start);
    if (err) return err;
    memcpy(p->a, start, sizeof start);
    memcpy(p->b, end, sizeof end);
    p->segment_start = boundary;
    s->deadline = boundary + ROW_UNITS;
    p->has_segment = 1;
    return OK;
}

static int tick_start(TickPlayer *p, int64_t boundary) {
    TickState *s = &p->state;
    p->active = p->pending;
    s->active_identity = p->active.identity;
    s->active_rows = p->active.n;
    s->started_once = 1;
    s->row = s->nq = p->blending = 0;
    int err = tick_event(p, boundary);
    return err ? err : tick_segment(p, boundary);
}

static int tick_advance(TickPlayer *p, int64_t now) {
    TickState *s = &p->state;
    int err;
    if (!s->active_identity) {
        if (!s->nq || now < p->pending.ready) return OK;
        if (!p->blending) {
            if ((err = tick_modes(p, now, p->pending.arms, NULL))) return err;
            p->blend_start = now;
            if (!s->started_once) {
                err = yc_ramp_init(&p->ramp, p->position, p->pending.t[0], 1.0 / 30, 1, 0);
                if (err) return err;
                /* The initial acceleration-limited move has a continuous
                 * duration. Quantize its completion once to a physics tick. */
                double ticks = ceil(500.0 * p->ramp.duration);
                if (!isfinite(ticks) || ticks >= (double)(INT64_MAX / 6)) return P_TIME;
                p->ramp_ticks = (int64_t)ticks;
            } else {
                memcpy(p->a, p->position, sizeof p->a);
                memcpy(p->b, p->pending.t[0], sizeof p->b);
                p->has_segment = 0;
            }
            p->blending = 1;
        }
        int64_t elapsed = now - p->blend_start;
        if (!s->started_once) {
            if (elapsed < TICK_UNITS * p->ramp_ticks) {
                int rc = yc_ramp_sample(&p->ramp, (double)elapsed / UNITS_PER_SECOND, p->position);
                return rc < 0 ? -rc : OK;
            }
            memcpy(p->position, p->ramp.target, sizeof p->position);
            if ((err = tick_start(p, now))) return err;
        } else {
            if (elapsed < ROW_UNITS) {
                s->phase_num = elapsed;
                s->phase_den = ROW_UNITS;
                double f = (double)elapsed / ROW_UNITS;
                for (int j = 0; j < NJ; ++j) p->position[j] = p->a[j] + f * (p->b[j] - p->a[j]);
                return OK;
            }
            memcpy(p->position, p->b, sizeof p->position);
            if ((err = tick_start(p, p->blend_start + ROW_UNITS))) return err;
        }
    }
    while (now >= s->deadline) {
        int64_t boundary = s->deadline;
        for (int j = 0; j < NJ; ++j) p->position[j] = clamp(p->b[j], p->bounds[j][0], p->bounds[j][1]);
        ++s->row;
        if ((err = tick_event(p, boundary))) return err;
        if (s->row == s->active_rows) {
            if (!p->connected) {
                s->active_identity = s->active_rows = 0;
                s->phase_num = s->phase_den = ROW_UNITS;
                return OK;
            }
            if ((err = tick_start(p, boundary))) return err;
        } else if ((err = tick_segment(p, boundary))) return err;
    }
    if (!p->connected && s->row + 1 == s->active_rows && s->nq && p->pending.ready <= now) {
        /* A late knot shortens just this interval. Keep the original deadline. */
        double f = (double)(now - p->segment_start) / (s->deadline - p->segment_start);
        double start[NJ];
        for (int j = 0; j < NJ; ++j)
            start[j] = clamp(p->a[j] + f * (p->b[j] - p->a[j]), p->bounds[j][0], p->bounds[j][1]);
        if ((err = tick_modes(p, now, p->pending.arms, start))) return err;
        memcpy(p->a, start, sizeof start);
        memcpy(p->b, p->pending.t[0], sizeof p->b);
        p->segment_start = now;
        p->connected = 1;
    }
    s->phase_num = now - p->segment_start;
    s->phase_den = s->deadline - p->segment_start;
    double f = (double)s->phase_num / s->phase_den;
    for (int j = 0; j < NJ; ++j)
        p->position[j] = clamp(p->a[j] + f * (p->b[j] - p->a[j]), p->bounds[j][0], p->bounds[j][1]);
    return OK;
}

int yc_tick_sample(TickPlayer *p, int64_t tick, double *out) {
    if (!valid_tick(tick) || tick < p->state.last_time) return P_TIME;
    p->state.last_time = tick;
    int64_t now = tick * TICK_UNITS;
    int err = tick_advance(p, now);
    if (err) return err;
    for (int k = 0; k < 2; ++k) if (p->held[k]) {
        double velocity[NJ];
        tick_settle(p, k, now, p->position, velocity);
    }
    memcpy(out, p->position, sizeof p->position);
    return OK;
}
