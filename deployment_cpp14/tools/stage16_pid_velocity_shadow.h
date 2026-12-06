#ifndef STAGE16_PID_VELOCITY_SHADOW_H
#define STAGE16_PID_VELOCITY_SHADOW_H
/* Portable C99 candidate for MCU diagnostic shadow only.
 * No HAL, FreeRTOS, PID or actuator dependencies.
 * Raw safety measurement is NOT replaced. Windows are 2/4 consecutive
 * encoder acquisitions, nominally 20/40 ms; actual summed dt is used.
 */
#include <stdint.h>
#include <math.h>

typedef struct {
    int16_t delta[4];
    uint32_t dt[4];
    unsigned count, next;
} PIDVelocityShadow;

typedef struct {
    float raw, v20, v40;
    uint32_t dt20, dt40;
    unsigned raw_valid, valid20, valid40;
} PIDVelocityEstimate;

static inline void pid_velocity_reset(PIDVelocityShadow *s)
{
    *s = (PIDVelocityShadow){0};
}

static inline PIDVelocityEstimate pid_velocity_push(
    PIDVelocityShadow *s, int16_t delta, uint32_t dt_ms,
    float metres_per_count, unsigned sample_valid)
{
    PIDVelocityEstimate e = {0};
    if (!sample_valid || !dt_ms || !isfinite(metres_per_count)
        || metres_per_count <= 0) {
        pid_velocity_reset(s);
        return e;
    }
    e.raw = (float)delta * metres_per_count / ((float)dt_ms * .001f);
    e.raw_valid = isfinite(e.raw);
    /* Candidate timing policy: reject non-nominal acquisitions for the
       estimates only. Never turn this into a raw safety bypass. */
    if (!e.raw_valid || dt_ms < 5 || dt_ms > 15) {
        pid_velocity_reset(s);
        return e;
    }
    s->delta[s->next] = delta;
    s->dt[s->next] = dt_ms;
    s->next = (s->next+1U)%4U;
    if (s->count < 4) ++s->count;
    int32_t count = 0;
    uint32_t duration = 0;
    for (unsigned i=1; i<=s->count; ++i) {
        const unsigned index = (s->next+4U-i)%4U;
        count += s->delta[index];
        duration += s->dt[index];
        if (i==2) {
            e.dt20=duration;
            e.v20=(float)count*metres_per_count/((float)duration*.001f);
            e.valid20=isfinite(e.v20);
        }
        if (i==4) {
            e.dt40=duration;
            e.v40=(float)count*metres_per_count/((float)duration*.001f);
            e.valid40=isfinite(e.v40);
        }
    }
    return e;
}
#endif
