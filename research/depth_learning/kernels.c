/* Optional FP32 CPU helpers. */
#include <math.h>
void phi(int n, float *restrict x, float *restrict d) {
    for (int i=0; i<n; ++i) {
        float z=x[i];
        float lo=1.f/(1.f+.8f*fmaxf(0.f,-.5f-z));
        float hi=1.f/(1.f+4.f*fmaxf(0.f,z-.5f));
        x[i]=z<-.5f ? -1.f+.625f*lo : z>.5f ? 1.f-.375f*hi : z+.5f*z*z;
        d[i]=z<-.5f ? .5f*lo*lo : z>.5f ? 1.5f*hi*hi : 1.f+z;
    }
}
void adam(int n, float *restrict w, float *restrict m, float *restrict v,
          const float *restrict g, float clip, float lr, float a, float b) {
    for(int i=0; i<n; ++i) {
        float grad=g[i]*clip;
        m[i]=.9f*m[i]+.1f*grad;
        v[i]=.999f*v[i]+.001f*grad*grad;
        w[i]=(1.f-.01f*lr)*w[i]-a*m[i]/(sqrtf(b*v[i])+1.e-8f);
    }
}
