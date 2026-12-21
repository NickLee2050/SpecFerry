#ifndef SPECFERRY_RK1828_GRAPH_C_API_H
#define SPECFERRY_RK1828_GRAPH_C_API_H

#include "devices/rk1828/bridge_status.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SpecFerryRk1828Graph SpecFerryRk1828Graph;

typedef struct SpecFerryRk1828Port {
  void *binding;
  size_t fp16_row_bytes;
} SpecFerryRk1828Port;

typedef struct SpecFerryRk1828RowLink {
  SpecFerryRk1828Graph *source;
  SpecFerryRk1828Port from;
  SpecFerryRk1828Port to;
} SpecFerryRk1828RowLink;

enum SpecFerryRk1828Layout {
  SPECFERRY_RK1828_NCHW,
  SPECFERRY_RK1828_NC1HWC2,
  SPECFERRY_RK1828_UNDEFINED,
};

/* Each call returns zero on success. The caller provides a 512-byte error buffer. */
int specferry_rk1828_open(const char *device, const char *directory, unsigned inputs,
                          unsigned outputs, unsigned first_core, SpecFerryRk1828Graph **graph,
                          char *error);
/* A nonzero capacity reserves at least that many bytes for a single output. The logical
 * row length and the SDK tensor attributes remain unchanged. Zero uses the SDK size. */
int specferry_rk1828_open_with_output_capacity(const char *device, const char *directory,
                                               unsigned inputs, unsigned outputs,
                                               unsigned first_core, size_t output_capacity,
                                               SpecFerryRk1828Graph **graph, char *error);
unsigned specferry_rk1828_core_mask(const SpecFerryRk1828Graph *graph);
int specferry_rk1828_open_pair(const char *device, const char *directory, unsigned inputs,
                               unsigned outputs, unsigned first_core, SpecFerryRk1828Graph **graph,
                               char *error);
/* Rebind ports after a shape change. The backing allocations remain live. */
int specferry_rk1828_select_shape(SpecFerryRk1828Graph *graph, unsigned id, char *error);
/* Graphs and their ports are single-threaded. Port handles expire when the graph closes.
 * fp16_row_bytes is zero for layouts outside the packed FP16 row contract. */
int specferry_rk1828_bind(SpecFerryRk1828Graph *graph, const char *name, int output,
                          SpecFerryRk1828Port *port, char *error);
int specferry_rk1828_write_row(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port port,
                               const void *source, size_t bytes, char *error);
int specferry_rk1828_run(SpecFerryRk1828Graph *graph, char *error);
/* Borrow freshly uploaded inputs or completed outputs for this synchronous call
 * only. The caller keeps each source graph and buffer live and unchanged. */
int specferry_rk1828_run_with_rows(SpecFerryRk1828Graph *target,
                                   const SpecFerryRk1828RowLink *links, size_t count, char *error);
int specferry_rk1828_read_row(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port port,
                              void *destination, size_t bytes, char *error);
int specferry_rk1828_check_fp16_layout(SpecFerryRk1828Port port, int layout, const unsigned *shape,
                                       unsigned rank, char *error);
int specferry_rk1828_write_fp16(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port port,
                                const void *source, size_t bytes, char *error);
int specferry_rk1828_read_fp16(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port port,
                               void *destination, size_t bytes, char *error);
size_t specferry_rk1828_port_allocation_bytes(SpecFerryRk1828Port port);
int specferry_rk1828_write_fp16_range(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port port,
                                      size_t offset, const void *source, size_t bytes, char *error);
int specferry_rk1828_read_fp16_range(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port port,
                                     size_t offset, void *destination, size_t bytes, char *error);
/* Synchronize and copy a packed FP16 row between compatible bound ports. */
int specferry_rk1828_transfer_row(SpecFerryRk1828Graph *source, SpecFerryRk1828Port output,
                                  SpecFerryRk1828Graph *target, SpecFerryRk1828Port input,
                                  char *error);
/* State transfers accept matching unquantized layouts or compact FP32 NCHW-to-NC1HWC2. */
int specferry_rk1828_zero_state(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port input,
                                char *error);
int specferry_rk1828_commit_state(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port output,
                                  SpecFerryRk1828Port input, char *error);
/* Exchange two dedicated compact FP16 state buffers in one single-core graph.
 * Call only after a successful synchronous run and any required output reads.
 * The next run consumes the previous output. All outputs become invalid until then. */
int specferry_rk1828_swap_state(SpecFerryRk1828Graph *graph, SpecFerryRk1828Port output,
                                SpecFerryRk1828Port input, char *error);
/* Consumes the graph even if release reports an error. */
int specferry_rk1828_close(SpecFerryRk1828Graph *graph, char *error);

#ifdef __cplusplus
}
#endif

#endif
