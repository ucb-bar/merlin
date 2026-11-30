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

void memrefCopy(int64_t bytes, UnrankedMemRef *source, UnrankedMemRef *target) {
  const int64_t rank = source->rank;
  RankedMemRef *src = source->data, *dst = target->data;
  int64_t count = 1;
  for (int64_t d = 0; d < rank; ++d)
    count *= src->shape[d];

  for (int64_t element = 0; element < count; ++element) {
    int64_t src_offset = src->offset, dst_offset = dst->offset;
    int64_t remaining = element;
    for (int64_t d = rank; d-- > 0;) {
      int64_t index = remaining % src->shape[d];
      remaining /= src->shape[d];
      src_offset += index * src->shape[rank + d];
      dst_offset += index * dst->shape[rank + d];
    }
    memcpy(dst->aligned + dst_offset * bytes, src->aligned + src_offset * bytes, bytes);
  }
}
