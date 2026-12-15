#ifndef MERLIN_HOST_MATH_H
#define MERLIN_HOST_MATH_H
#ifdef __cplusplus
extern "C" {
#endif
int merlin_host_check_fp_env(void);
double merlin_host_pow(double x, double y);
float merlin_host_powf(float x, float y);
double merlin_host_sin(double x);
double merlin_host_cos(double x);
float merlin_host_expf(float x);
float merlin_host_sinf(float x);
float merlin_host_cosf(float x);
float merlin_host_sqrtf(float x);
float merlin_host_tanhf(float x);
float merlin_host_erff(float x);
#ifdef __cplusplus
}
#endif
#endif
