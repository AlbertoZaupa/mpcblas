#ifndef MEMPOOL_H
#define MEMPOOL_H

#include <defs.h>
#include <stdlib.h>

/*
Utility for allocating chunks of memory with the same lifetime.
(Typical in numerical applications)
*/

typedef struct {
    u8* data;
    u64 size;
    u8* curr;
} mempool;


void mempool_init(mempool* pool, u64 nbytes) {
    pool->data = (u8*) malloc(nbytes);
    pool->size = nbytes;
    pool->curr = pool->data;
} 

/*
Reallocate the memory pool, with increased size.
(we must have nbytes > pool->size)
*/
void mempool_realloc(mempool* pool, u64 new_size) {
    u8* tmp = pool->data;
    u64 occupied = (u64) (pool->curr - pool->data);

    pool->data = (u8*) malloc(new_size);
    // Copy data into new memory
    for (u64 i=0; i<occupied; ++i) pool->data[i] = tmp[i];
    
    pool->curr = pool->data + occupied;
    pool->size = new_size;
    free(tmp);
}

/*
Reallocate memory if queried amount of data does not
fit in the current pool.
*/
void conditional_realloc(mempool* pool, u64 nbytes) {
    if (pool->curr + nbytes > pool->data + pool->size) {
        u64 new_size = pool->size;
        while (new_size < (u64) (pool->curr - pool->data + nbytes)) new_size <<= 1;
        mempool_realloc(pool, new_size);
    }
}

/*
Query an amount of memory to be provided by the pool.
*/
u8* mempool_alloc(mempool* pool, u64 nbytes) {
    conditional_realloc(pool, nbytes);
    u8* tmp = pool->curr;
    pool->curr += nbytes;
    return tmp;
}

/*
Same as above, but returns 64B aligned pointer.
*/
u8* mempool_alloc_64B_aligned(mempool* pool, u64 nbytes) {
    u64 padding = 0;
    if (((u64)pool->curr) & 63) {
        padding = 64 - (((u64)pool->curr) & 63);
    }
    
    conditional_realloc(pool, nbytes + padding);
    
    pool->curr += padding;
    u8* tmp = pool->curr;
    pool->curr += nbytes;
    return tmp;
}

void mempool_free(mempool* pool) {
    free(pool->data);
}

#endif