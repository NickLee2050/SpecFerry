#ifndef SPECFERRY_QWEN4_DELTA_M1_C_API_H
#define SPECFERRY_QWEN4_DELTA_M1_C_API_H

#include "devices/rk1828/bridge_status.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SpecFerryQwen4DeltaM1 SpecFerryQwen4DeltaM1;

/* The FP32 weights are packed as convolution, dt_bias, A_log and norm. */
int specferry_qwen4_delta_open(const float *weights, size_t count, SpecFerryQwen4DeltaM1 **model,
                               char *error);
/* Qwen3.5-9B uses the same layout and advance/reset/close functions with a SiLU output gate. */
int specferry_qwen35_9b_delta_open(const float *weights, size_t count,
                                   SpecFerryQwen4DeltaM1 **model, char *error);
void specferry_qwen4_delta_reset(SpecFerryQwen4DeltaM1 *model);
int specferry_qwen4_delta_restore(SpecFerryQwen4DeltaM1 *model, const float *convolution,
                                  size_t convolution_count, const float *recurrent,
                                  size_t recurrent_count, char *error);
/* Copy the current convolution and recurrent state into caller-owned diagnostic buffers. */
int specferry_qwen4_delta_snapshot(const SpecFerryQwen4DeltaM1 *model, float *convolution,
                                   size_t convolution_count, float *recurrent,
                                   size_t recurrent_count, char *error);
int specferry_qwen4_delta_advance(SpecFerryQwen4DeltaM1 *model, const float *projection,
                                  size_t projection_count, float *output, size_t output_count,
                                  char *error);
void specferry_qwen4_delta_close(SpecFerryQwen4DeltaM1 *model);

/* Shared by Decode stages. Each call is synchronous, with the caller counted
 * in threads. Calls must not overlap. Close only after the last call returns. */
typedef struct SpecFerryQwen4DeltaTeam SpecFerryQwen4DeltaTeam;
int specferry_qwen4_delta_team_open(size_t threads, SpecFerryQwen4DeltaTeam **team, char *error);
int specferry_qwen4_delta_team_advance(SpecFerryQwen4DeltaTeam *team, SpecFerryQwen4DeltaM1 *model,
                                       const float *projection, size_t projection_count,
                                       float *output, size_t output_count, char *error);
void specferry_qwen4_delta_team_close(SpecFerryQwen4DeltaTeam *team);

#ifdef __cplusplus
}
#endif

#endif
