// atomic_add//atomic_inc/atomic_dec/atomic_sub
static inline int _vx_atomic_add_asm(volatile void *addr, int value)
{
    int old_value;
    __asm__ volatile(
        "amoadd.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}

int _Z14_cl_atomic_addPU8CLglobalVii(volatile void *ptr, int val)
{
    return _vx_atomic_add_asm(ptr, val);
}

int _Z14_cl_atomic_addPU7CLlocalVii(volatile void *ptr, int val)
{
    return _vx_atomic_add_asm(ptr, val);
}

unsigned int _Z14_cl_atomic_addPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_add_asm(ptr, (int)val);
}

unsigned int _Z14_cl_atomic_addPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_add_asm(ptr, (int)val);
}

// atomic_inc

int _Z14_cl_atomic_incPU8CLglobalVi(volatile void *ptr)
{
    return _vx_atomic_add_asm(ptr, 1);
}

int _Z14_cl_atomic_incPU7CLlocalVi(volatile void *ptr)
{
    return _vx_atomic_add_asm(ptr, 1);
}

unsigned int _Z14_cl_atomic_incPU8CLglobalVj(volatile void *ptr)
{
    return _vx_atomic_add_asm(ptr, 1);
}

unsigned int _Z14_cl_atomic_incPU7CLlocalVj(volatile void *ptr)
{
    return _vx_atomic_add_asm(ptr, 1);
}

// atomic_dec

int _Z14_cl_atomic_decPU8CLglobalVi(volatile void *ptr)
{
    return _vx_atomic_add_asm(ptr, -1);
}

int _Z14_cl_atomic_decPU7CLlocalVi(volatile void *ptr)
{
    return _vx_atomic_add_asm(ptr, -1);
}

unsigned int _Z14_cl_atomic_decPU7CLlocalVj(volatile void *ptr)
{
    return _vx_atomic_add_asm(ptr, -1);
}

unsigned int _Z14_cl_atomic_decPU8CLglobalVj(volatile void *ptr)
{
    return _vx_atomic_add_asm(ptr, -1);
}

// atomic_sub

int _Z14_cl_atomic_subPU7CLlocalVii(volatile void *ptr, int val)
{
    return _vx_atomic_add_asm(ptr, -val);
}

int _Z14_cl_atomic_subPU8CLglobalVii(volatile void *ptr, int val)
{
    return _vx_atomic_add_asm(ptr, -val);
}

unsigned int _Z14_cl_atomic_subPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_add_asm(ptr, -(int)val);
}

unsigned int _Z14_cl_atomic_subPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_add_asm(ptr, -(int)val);
}

// atomic_max

static inline int _vx_atomic_max_asm(volatile void *addr, int value)
{
    int old_value;
    __asm__ volatile(
        "amomax.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}

int _Z14_cl_atomic_maxPU7CLlocalVii(volatile void *ptr, int val)
{
    return _vx_atomic_max_asm(ptr, val);
}

int _Z14_cl_atomic_maxPU8CLglobalVii(volatile void *ptr, int val)
{
    return _vx_atomic_max_asm(ptr, val);
}

static inline unsigned int _vx_atomic_maxu_asm(volatile void *addr, unsigned int value)
{
    unsigned int old_value;
    __asm__ volatile(
        "amomaxu.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}

unsigned int _Z14_cl_atomic_maxPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_maxu_asm(ptr, val);
}

unsigned int _Z14_cl_atomic_maxPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_maxu_asm(ptr, val);
}

// atomic_min

static inline int _vx_atomic_min_asm(volatile void *addr, int value)
{
    int old_value;
    __asm__ volatile(
        "amomin.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}

int _Z14_cl_atomic_minPU7CLlocalVii(volatile void *ptr, int val)
{
    return _vx_atomic_min_asm(ptr, val);
}

int _Z14_cl_atomic_minPU8CLglobalVii(volatile void *ptr, int val)
{
    return _vx_atomic_min_asm(ptr, val);
}

static inline unsigned int _vx_atomic_minu_asm(volatile void *addr, unsigned int value)
{
    unsigned int old_value;
    __asm__ volatile(
        "amominu.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}

unsigned int _Z14_cl_atomic_minPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_minu_asm(ptr, val);
}

unsigned int _Z14_cl_atomic_minPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_minu_asm(ptr, val);
}

// atomic_xor

static inline int _vx_atomic_xor_asm(volatile void *addr, int value)
{
    int old_value;
    __asm__ volatile(
        "amoxor.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}

int _Z14_cl_atomic_xorPU7CLlocalVii(volatile void *ptr, int val)
{
    return _vx_atomic_xor_asm(ptr, val);
}

int _Z14_cl_atomic_xorPU8CLglobalVii(volatile void *ptr, int val)
{
    return _vx_atomic_xor_asm(ptr, val);
}

unsigned int _Z14_cl_atomic_xorPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_xor_asm(ptr, (int)val);
}

unsigned int _Z14_cl_atomic_xorPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_xor_asm(ptr, (int)val);
}
// atomic_or

static inline int _vx_atomic_or_asm(volatile void *addr, int value)
{
    int old_value;
    __asm__ volatile(
        "amoor.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}

int _Z13_cl_atomic_orPU7CLlocalVii(volatile void *ptr, int val)
{
    return _vx_atomic_or_asm(ptr, val);
}

int _Z13_cl_atomic_orPU8CLglobalVii(volatile void *ptr, int val)
{
    return _vx_atomic_or_asm(ptr, val);
}

unsigned int _Z13_cl_atomic_orPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_or_asm(ptr, (int)val);
}

unsigned int _Z13_cl_atomic_orPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_or_asm(ptr, (int)val);
}

// atomic_and

static inline int _vx_atomic_and_asm(volatile void *addr, int value)
{
    int old_value;
    __asm__ volatile(
        "amoand.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}

int _Z14_cl_atomic_andPU7CLlocalVii(volatile void *ptr, int val)
{
    return _vx_atomic_and_asm(ptr, val);
}

int _Z14_cl_atomic_andPU8CLglobalVii(volatile void *ptr, int val)
{
    return _vx_atomic_and_asm(ptr, val);
}

unsigned int _Z14_cl_atomic_andPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_and_asm(ptr, (int)val);
}

unsigned int _Z14_cl_atomic_andPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_and_asm(ptr, (int)val);
}

// atomic_xchg

static inline int _vx_atomic_xchg_asm(volatile void *addr, int value)
{
    int old_value;
    __asm__ volatile(
        "amoswap.w %0, %2, (%1)"
        : "=r"(old_value)
        : "r"(addr), "r"(value)
        : "memory");
    return old_value;
}
int _Z15_cl_atomic_xchgPU8CLglobalVii(volatile void *ptr, int val)
{
    return _vx_atomic_xchg_asm(ptr, val);
}

int _Z15_cl_atomic_xchgPU7CLlocalVii(volatile void *ptr, int val)
{
    return _vx_atomic_xchg_asm(ptr, val);
}

unsigned int _Z15_cl_atomic_xchgPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_xchg_asm(ptr, (int)val);
}

unsigned int _Z15_cl_atomic_xchgPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _vx_atomic_xchg_asm(ptr, (int)val);
}

// atomic_cmpxchg

static inline __attribute__((always_inline)) int _vx_lr_w(volatile void *addr)
{
    int value;
    __asm__ volatile(
        "lr.w %0, (%1)"
        : "=r"(value)
        : "r"(addr)
        : "memory");
    return value;
}

static inline __attribute__((always_inline)) int _vx_sc_w(volatile void *addr, int value)
{
    int failed;
    __asm__ volatile(
        "sc.w %0, %2, (%1)"
        : "=r"(failed)
        : "r"(addr), "r"(value)
        : "memory");
    return failed;
}

// The retry loop is C, not assembly: a branch inside an asm block is invisible
// to the compiler's SIMT divergence handling, and a Vortex branch follows the
// warp's last active thread. Lanes of one warp contending on the same word then
// take another lane's outcome: a lane whose store-conditional failed leaves the
// loop as if it had succeeded, or one that succeeded retries and stores again.
static inline int _vx_atomic_cmpxchg(volatile void *addr, int cmp_val, int new_val)
{
    int old_val;
    do {
        old_val = _vx_lr_w(addr);
        if (old_val != cmp_val) {
            break;
        }
    } while (_vx_sc_w(addr, new_val) != 0);
    return old_val;
}

int _Z18_cl_atomic_cmpxchgPU7CLlocalViii(volatile void *ptr, int cmp_val, int new_val)
{
    return _vx_atomic_cmpxchg(ptr, cmp_val, new_val);
}

int _Z18_cl_atomic_cmpxchgPU8CLglobalViii(volatile void *ptr, int cmp_val, int new_val)
{
    return _vx_atomic_cmpxchg(ptr, cmp_val, new_val);
}

unsigned int _Z18_cl_atomic_cmpxchgPU7CLlocalVjjj(volatile void *ptr, unsigned int cmp_val, unsigned int new_val)
{
    return _vx_atomic_cmpxchg(ptr, (int)cmp_val, (int)new_val);
}

unsigned int _Z18_cl_atomic_cmpxchgPU8CLglobalVjjj(volatile void *ptr, unsigned int cmp_val, unsigned int new_val)
{
    return _vx_atomic_cmpxchg(ptr, (int)cmp_val, (int)new_val);
}

// atomic_xchg on float: the same swap on the value's bits

float _Z15_cl_atomic_xchgPU8CLglobalVff(volatile void *ptr, float val)
{
    union { float f; int i; } in = { .f = val }, out;
    out.i = _vx_atomic_xchg_asm(ptr, in.i);
    return out.f;
}

float _Z15_cl_atomic_xchgPU7CLlocalVff(volatile void *ptr, float val)
{
    union { float f; int i; } in = { .f = val }, out;
    out.i = _vx_atomic_xchg_asm(ptr, in.i);
    return out.f;
}

// atom_*: the cl_khr_{global,local}_int32_{base,extended}_atomics names of the
// 32-bit atomic_* functions above

int _Z12_cl_atom_incPU8CLglobalVi(volatile void *ptr)
{
    return _Z14_cl_atomic_incPU8CLglobalVi(ptr);
}

int _Z12_cl_atom_decPU8CLglobalVi(volatile void *ptr)
{
    return _Z14_cl_atomic_decPU8CLglobalVi(ptr);
}

int _Z12_cl_atom_addPU8CLglobalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_addPU8CLglobalVii(ptr, val);
}

int _Z12_cl_atom_subPU8CLglobalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_subPU8CLglobalVii(ptr, val);
}

int _Z13_cl_atom_xchgPU8CLglobalVii(volatile void *ptr, int val)
{
    return _Z15_cl_atomic_xchgPU8CLglobalVii(ptr, val);
}

int _Z12_cl_atom_minPU8CLglobalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_minPU8CLglobalVii(ptr, val);
}

int _Z12_cl_atom_maxPU8CLglobalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_maxPU8CLglobalVii(ptr, val);
}

int _Z12_cl_atom_andPU8CLglobalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_andPU8CLglobalVii(ptr, val);
}

int _Z11_cl_atom_orPU8CLglobalVii(volatile void *ptr, int val)
{
    return _Z13_cl_atomic_orPU8CLglobalVii(ptr, val);
}

int _Z12_cl_atom_xorPU8CLglobalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_xorPU8CLglobalVii(ptr, val);
}

int _Z16_cl_atom_cmpxchgPU8CLglobalViii(volatile void *ptr, int cmp_val, int new_val)
{
    return _Z18_cl_atomic_cmpxchgPU8CLglobalViii(ptr, cmp_val, new_val);
}

unsigned int _Z12_cl_atom_incPU8CLglobalVj(volatile void *ptr)
{
    return _Z14_cl_atomic_incPU8CLglobalVj(ptr);
}

unsigned int _Z12_cl_atom_decPU8CLglobalVj(volatile void *ptr)
{
    return _Z14_cl_atomic_decPU8CLglobalVj(ptr);
}

unsigned int _Z12_cl_atom_addPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_addPU8CLglobalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_subPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_subPU8CLglobalVjj(ptr, val);
}

unsigned int _Z13_cl_atom_xchgPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _Z15_cl_atomic_xchgPU8CLglobalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_minPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_minPU8CLglobalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_maxPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_maxPU8CLglobalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_andPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_andPU8CLglobalVjj(ptr, val);
}

unsigned int _Z11_cl_atom_orPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _Z13_cl_atomic_orPU8CLglobalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_xorPU8CLglobalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_xorPU8CLglobalVjj(ptr, val);
}

unsigned int _Z16_cl_atom_cmpxchgPU8CLglobalVjjj(volatile void *ptr, unsigned int cmp_val, unsigned int new_val)
{
    return _Z18_cl_atomic_cmpxchgPU8CLglobalVjjj(ptr, cmp_val, new_val);
}

int _Z12_cl_atom_incPU7CLlocalVi(volatile void *ptr)
{
    return _Z14_cl_atomic_incPU7CLlocalVi(ptr);
}

int _Z12_cl_atom_decPU7CLlocalVi(volatile void *ptr)
{
    return _Z14_cl_atomic_decPU7CLlocalVi(ptr);
}

int _Z12_cl_atom_addPU7CLlocalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_addPU7CLlocalVii(ptr, val);
}

int _Z12_cl_atom_subPU7CLlocalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_subPU7CLlocalVii(ptr, val);
}

int _Z13_cl_atom_xchgPU7CLlocalVii(volatile void *ptr, int val)
{
    return _Z15_cl_atomic_xchgPU7CLlocalVii(ptr, val);
}

int _Z12_cl_atom_minPU7CLlocalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_minPU7CLlocalVii(ptr, val);
}

int _Z12_cl_atom_maxPU7CLlocalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_maxPU7CLlocalVii(ptr, val);
}

int _Z12_cl_atom_andPU7CLlocalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_andPU7CLlocalVii(ptr, val);
}

int _Z11_cl_atom_orPU7CLlocalVii(volatile void *ptr, int val)
{
    return _Z13_cl_atomic_orPU7CLlocalVii(ptr, val);
}

int _Z12_cl_atom_xorPU7CLlocalVii(volatile void *ptr, int val)
{
    return _Z14_cl_atomic_xorPU7CLlocalVii(ptr, val);
}

int _Z16_cl_atom_cmpxchgPU7CLlocalViii(volatile void *ptr, int cmp_val, int new_val)
{
    return _Z18_cl_atomic_cmpxchgPU7CLlocalViii(ptr, cmp_val, new_val);
}

unsigned int _Z12_cl_atom_incPU7CLlocalVj(volatile void *ptr)
{
    return _Z14_cl_atomic_incPU7CLlocalVj(ptr);
}

unsigned int _Z12_cl_atom_decPU7CLlocalVj(volatile void *ptr)
{
    return _Z14_cl_atomic_decPU7CLlocalVj(ptr);
}

unsigned int _Z12_cl_atom_addPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_addPU7CLlocalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_subPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_subPU7CLlocalVjj(ptr, val);
}

unsigned int _Z13_cl_atom_xchgPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _Z15_cl_atomic_xchgPU7CLlocalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_minPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_minPU7CLlocalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_maxPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_maxPU7CLlocalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_andPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_andPU7CLlocalVjj(ptr, val);
}

unsigned int _Z11_cl_atom_orPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _Z13_cl_atomic_orPU7CLlocalVjj(ptr, val);
}

unsigned int _Z12_cl_atom_xorPU7CLlocalVjj(volatile void *ptr, unsigned int val)
{
    return _Z14_cl_atomic_xorPU7CLlocalVjj(ptr, val);
}

unsigned int _Z16_cl_atom_cmpxchgPU7CLlocalVjjj(volatile void *ptr, unsigned int cmp_val, unsigned int new_val)
{
    return _Z18_cl_atomic_cmpxchgPU7CLlocalVjjj(ptr, cmp_val, new_val);
}
