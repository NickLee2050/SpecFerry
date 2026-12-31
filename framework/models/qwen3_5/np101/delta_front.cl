// Truncate at the two explicit F32 -> F16 casts from the compiled graph.
inline float sf_truncate(float x) {
  if (fabs(x) < 0.00006103515625f) {
    return trunc(x * 16777216.0f) * (1.0f / 16777216.0f);
  }
  return as_float(as_uint(clamp(x,-65504.0f,65504.0f)) & 0xffffe000u);
}

// Round only at the original model's half-precision boundaries.
inline float sf_round(float x) {
  if (fabs(x) < 0.00006103515625f) {
    return rint(x * 16777216.0f) * (1.0f / 16777216.0f);
  }
  if (fabs(x) >= 65520.0f) {
    return copysign(INFINITY, x);
  }
  const uint bits = as_uint(x);
  return as_float((bits + 4095u + ((bits >> 13) & 1u)) & 0xffffe000u);
}

inline float sf_act(read_only image2d_t x, read_only image2d_t hist,
                    read_only image2d_t coeff, const int c, const int row) {
  float s = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const int t = row - 3 + i;
    const float val = t < 0 ? read_imagef(hist,(int2)(t+4,c)).x : read_imagef(x,(int2)(c,t)).x;
    s += val * read_imagef(coeff,(int2)(i,c)).x;
  }
  const float f = sf_truncate(s);
  return sf_round(f / (1.0f + exp(-f)));
}

__kernel __attribute__((reqd_work_group_size(16, 1, 1)))
void sf_delta_frontpacked(read_only image2d_t a, read_only image2d_t b, read_only image2d_t x,
                    read_only image2d_t hist, read_only image2d_t weights,
                    write_only image2d_t conv, write_only image2d_t beta,
                    write_only image2d_t decay, write_only image2d_t keys,
                    write_only image2d_t queries, write_only image2d_t values) {
  const int lane = get_local_id(0);
  const int idx = get_global_id(1);
  const int head = idx % 16;
  const int row = idx / 16;
  __local float2 sums[16];
  if (lane == 0) {
    const int2 p = (int2)(head,row);
    const float rate = read_imagef(weights,(int2)(1,6144+head)).x;
    const float time = read_imagef(a,p).x + read_imagef(weights,(int2)(0,6144+head)).x;
    const float y = read_imagef(b,p).x;
    write_imagef(beta,p,(float4)(sf_round(1.0f/(1.0f+exp(-y))),0,0,0));
    write_imagef(decay,p,(float4)(exp(-rate*(fmax(time,0.0f)+log1p(exp(-fabs(time))))),0,0,0));
  }
  float2 qk[8];
  float2 sum = (float2)(0);
  for (int i=0; i<8; ++i) {
    const int l = lane + 16*i;
    const int c = 128*head + l;
    if (row >= 28) {
      for (int j=0; j<3; ++j) {
        const int channel=c+2048*j;
        write_imagef(conv,(int2)(row-28,channel),read_imagef(x,(int2)(channel,row)));
      }
    }
    const float q = sf_act(x,hist,weights,c,row);
    const float k = sf_act(x,hist,weights,c+2048,row);
    const float v = sf_act(x,hist,weights,c+4096,row);
    qk[i] = (float2)(q,k);
    sum += qk[i]*qk[i];
    write_imagef(values,(int2)(l,idx),(float4)(v,0,0,0));
  }
  sums[lane] = sum;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane<4) {
    sums[lane] = (sums[lane]+sums[lane+4])+(sums[lane+8]+sums[lane+12]);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float2 norm = sqrt((sums[0]+sums[1])+(sums[2]+sums[3])+1.0e-6f);
  for (int i=0;i<8;++i) {
    const int2 p=(int2)(lane+16*i,idx);
    const float2 z=qk[i]/norm;
    write_imagef(keys,p,(float4)(sf_truncate(z.y),0,0,0));
    write_imagef(queries,p,(float4)(sf_truncate(z.x)*0.0883883476483f,0,0,0));
  }
}
