/* Host-only test: links the real STM32 pid.c; never touches hardware.
 * The count sequences are synthetic, not reconstructed 10ms vehicle data.
 */
#include "stage16_pid_velocity_shadow.h"
#include "pid.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static const float d = (13.0f/38.0f)*(3.14159265358979323846f*.065f)/(11.f*4.f*19.f);
static int closef(float a,float b) { return fabsf(a-b)<1e-6f; }
static void test_window(void)
{
    PIDVelocityShadow s={0};
    PIDVelocityEstimate e=pid_velocity_push(&s,12,10,d,1);
    assert(e.raw_valid && !e.valid20 && !e.valid40);
    e=pid_velocity_push(&s,11,10,d,1);
    assert(e.valid20 && !e.valid40 && closef(e.v20,23*d/.02f));
    e=pid_velocity_push(&s,14,10,d,1);
    assert(!e.valid40 && closef(e.raw,14*d/.01f));
    e=pid_velocity_push(&s,11,10,d,1);
    assert(e.valid40 && e.dt40==40 && closef(e.v40,48*d/.04f));
    e=pid_velocity_push(&s,15,10,d,1);
    assert(e.raw>.12f && e.v40<.12f);
    pid_velocity_reset(&s);
    pid_velocity_push(&s,10,9,d,1);
    e=pid_velocity_push(&s,13,12,d,1);
    assert(e.dt20==21 && closef(e.v20,23*d/.021f));
    pid_velocity_push(&s,-3,10,d,1);
    e=pid_velocity_push(&s,-2,10,d,1);
    assert(closef(e.v20,-5*d/.02f) && e.valid40 && e.dt40==41);
    e=pid_velocity_push(&s,12,0,d,1);
    assert(!e.raw_valid && !e.valid20 && !e.valid40);
    e=pid_velocity_push(&s,12,10,d,1);
    assert(!e.valid20 && !e.valid40);
    e=pid_velocity_push(&s,24,20,d,1);
    assert(e.raw_valid && !e.valid20 && !e.valid40);
    e=pid_velocity_push(&s,12,10,d,1);
    assert(!e.valid20);
    e=pid_velocity_push(&s,12,10,d,0);
    assert(!e.raw_valid && !e.valid20);
    e=pid_velocity_push(&s,12,10,d,1);
    assert(!e.valid20);
    printf("pid_velocity_window_contract=PASS\n");
}

typedef struct { double sum, sumsq, lo, hi; unsigned n; } Stats;
static void add(Stats *s,double v)
{
    if (!s->n || v<s->lo) s->lo=v;
    if (!s->n || v>s->hi) s->hi=v;
    s->sum+=v;s->sumsq+=v*v;++s->n;
}
static double stddev(Stats s)
{
    const double mean=s.sum/s.n;
    return sqrt(fmax(0,s.sumsq/s.n-mean*mean));
}
static void synthetic_pid(void)
{
    const float kp=63099.8111f,ki=1237862.3732f,kd=124.457f,kf=22599.f;
    const float limit=8399.f, band=.5f*limit/ki;
    const int16_t count[4]={12,11,14,11};
    const char *names[3]={"10ms","20ms","40ms"};
    PIDVelocityShadow s={0};
    PID_Handle_t pid[3];
    Stats v[3]={{0}},pwm[3]={{0}};
    for (unsigned i=0;i<3;++i) {
        PID_Init(&pid[i],kp,ki,kd,kf,0,limit,-band,band);
        PID_SetSetpoint(&pid[i],.1f);
    }
    for(unsigned k=0;k<404;++k) {
        PIDVelocityEstimate e=pid_velocity_push(&s,count[k%4],10,d,1);
        if (!e.valid40)continue;
        const float feedback[3]={e.raw,e.v20,e.v40};
        for(unsigned i=0;i<3;++i) {
            /* Initialize derivative memory from the first available sample,
               equally for all branches; avoid an artificial startup kick. */
            if (k==3) pid[i].prev_measure=feedback[i];
            const float u=PID_Update(&pid[i],feedback[i],.01f);
            assert(isfinite(u) && u>=0 && u<=limit);
            if(k>=4) {add(&v[i],feedback[i]);add(&pwm[i],u);}
        }
    }
    puts("Synthetic periodic count replay; same recorded input for all PID copies");
    puts("window,velocity_mean,velocity_std,pwm_mean,pwm_std,pwm_min,pwm_max");
    for(unsigned i=0;i<3;++i)
        printf("%s,%.9f,%.9f,%.3f,%.3f,%.3f,%.3f\n",names[i],
               v[i].sum/v[i].n,stddev(v[i]),pwm[i].sum/pwm[i].n,
               stddev(pwm[i]),pwm[i].lo,pwm[i].hi);
    assert(stddev(v[2])<stddev(v[1]) && stddev(v[1])<stddev(v[0]));
    /* This is open-loop signal replay, not a stability criterion. */
    puts("pid_synthetic_replay_contract=PASS");
}
int main(void)
{
    test_window();
    synthetic_pid();
    return 0;
}
