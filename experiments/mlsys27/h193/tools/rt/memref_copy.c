/* Copy a potentially strided memref on a bare-metal host. MLIR's runner-utils
 * memrefCopy ABI passes two unranked descriptors. Their ranks, element type,
 * and logical sizes agree by construction of the source memref.copy op. */
#include <stdint.h>
#include <string.h>

typedef struct {
  void *allocated;
  unsigned char *aligned;
  int64_t offset;
  int64_t shape[];  /* sizes[rank] followed by strides[rank], in elements */
} RankedMemRef;

typedef struct {
  int64_t rank;
  RankedMemRef *data;
} UnrankedMemRef;

static void copy_run(unsigned char *target, const unsigned char *source,
                     size_t bytes, size_t elements) {
  if (target == source)
    return;
  uintptr_t dst = (uintptr_t)target, src = (uintptr_t)source;
  size_t length = bytes * elements;
  if ((dst > src ? dst - src : src - dst) >= length) {
    memcpy(target, source, length);
    return;
  }

  /* Preserve the original forward copy order for aliasing descriptors. */
  if ((dst > src ? dst - src : src - dst) >= bytes) {
    for (size_t i = 0; i < elements; ++i)
      memcpy(target + i * bytes, source + i * bytes, bytes);
    return;
  }
  for (size_t i = 0; i < elements; ++i) {
    unsigned char *to = target + i * bytes;
    const unsigned char *from = source + i * bytes;
    if (dst > src) {
      for (size_t j = bytes; j > 0; --j)
        to[j - 1] = from[j - 1];
    } else {
      for (size_t j = 0; j < bytes; ++j)
        to[j] = from[j];
    }
  }
}

void memrefCopy(int64_t bytes, UnrankedMemRef *source, UnrankedMemRef *target) {
  const int64_t rank = source->rank;
  RankedMemRef *src = source->data, *dst = target->data;
  for (int64_t d = 0; d < rank; ++d)
    if (src->shape[d] == 0)
      return;

  const int64_t *src_stride = src->shape + rank;
  const int64_t *dst_stride = dst->shape + rank;
  int64_t outer_rank = rank, run_elements = 1;
  while (outer_rank > 0) {
    const int64_t d = outer_rank - 1, extent = src->shape[d];
    if (extent != 1 && (src_stride[d] != run_elements || dst_stride[d] != run_elements))
      break;
    run_elements *= extent;
    --outer_rank;
  }

  int64_t indices[outer_rank ? outer_rank : 1];
  for (int64_t d = 0; d < outer_rank; ++d)
    indices[d] = 0;
  int64_t src_offset = src->offset, dst_offset = dst->offset;
  for (;;) {
    copy_run(dst->aligned + dst_offset * bytes, src->aligned + src_offset * bytes,
             bytes, run_elements);
    int64_t d = outer_rank - 1;
    for (; d >= 0; --d) {
      if (indices[d] + 1 < src->shape[d]) {
        ++indices[d];
        src_offset += src_stride[d];
        dst_offset += dst_stride[d];
        break;
      }
      src_offset -= indices[d] * src_stride[d];
      dst_offset -= indices[d] * dst_stride[d];
      indices[d] = 0;
    }
    if (d < 0)
      return;
  }
}
