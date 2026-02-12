#ifndef MEMPOOL_H
#define MEMPOOL_H

#include <defs.h>
#include <stdlib.h>
#include <stdio.h>

/*
Utility for allocating chunks of memory with the same lifetime.
(Typical in numerical applications)
*/

typedef struct {
    u8* data;
    u64 size;
    u8* curr;
} mempool;


static inline void mempool_init(mempool* pool, u64 nbytes, u64 _64B_aligned) {
    pool->data = (u8*) malloc(nbytes + ((_64B_aligned == 1) ? 64 : 0));
    pool->size = nbytes + ((_64B_aligned == 1) ? 64 : 0);
    pool->curr = pool->data;
    for (u64 i=0; i<pool->size; ++i) pool->data[i] = 0;
}

/*
Kill the program if allocation cannot be carried out.
*/
static inline void kill_if_allocation_exceeds_size(mempool* pool, u64 nbytes) {
    if ((u64)pool->curr + nbytes > (u64)(pool->data + pool->size)) {
        printf("Memory pool is not large enough to host required allocation.\n");
        printf("Remaining size: %lu B\n", (long unsigned int)(pool->data + pool->size - pool->curr));
        printf("Requested: %lu B\n", (long unsigned int) nbytes);
        exit(1);
    }
}

/*
Query an amount of memory to be provided by the pool.
*/
static inline u8* mempool_alloc(mempool* pool, u64 nbytes) {
    kill_if_allocation_exceeds_size(pool, nbytes);
    u8* tmp = pool->curr;
    pool->curr += nbytes;
    return tmp;
}

/*
Same as above, but returns 64B aligned pointer.
*/
static inline u8* mempool_alloc_64B_aligned(mempool* pool, u64 nbytes) {
    u64 padding = 0;
    if (((u64)pool->curr) & 63) {
        padding = 64 - (((u64)pool->curr) & 63);
    }
    kill_if_allocation_exceeds_size(pool, nbytes + padding);
    
    pool->curr += padding;
    u8* tmp = pool->curr;
    pool->curr += nbytes;
    return tmp;
}

static inline void mempool_free(mempool* pool) {
    free(pool->data);
}

#endif