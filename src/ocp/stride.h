#ifndef OCP_STRIDE_H
#define OCP_STRIDE_H

static inline u64 ocp_matrix_elems(u64 rows, u64 cols, u64 th) {
    return ((rows + th - 1) / th) * th * cols;
}

#endif
