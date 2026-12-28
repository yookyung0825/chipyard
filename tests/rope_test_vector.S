.section .text._start
.globl _start

.macro VFROPE_VX vd, vs2, rs1
    .word ((0x12 << 26) | (1 << 25) | (\vs2 << 20) | (\rs1 << 15) | (0x4 << 12) | (\vd << 7) | 0x57)
.endm

_start:
    li      t0, 0x600
    csrs    mstatus, t0
    li      t0, 8
    vsetvli zero, t0, e16, m1, ta, ma
    
    la      t1, input_data
    vle16.v v1, (t1)        # v1 = input
    vadd.vv v2, v1, v1      # v2 = input * 2

    li      t2, 65
    slli    t2, t2, 16      # m=65
    li      t3, 0           # idx=0
    or      x3, t2, t3

    # 1. RAW Hazard
    VFROPE_VX    3, 1, 3
    vadd.vv     v4, v3, v2

    # 2. Writeback Collision
    VFROPE_VX    5, 1, 3
    vadd.vv     v6, v2, v2
    vadd.vv     v7, v2, v2
    vadd.vv     v8, v2, v2
    vadd.vv     v9, v2, v2

    # 3. WAR Hazard
    VFROPE_VX    10, 1, 3
    vadd.vv     v1, v2, v2

    # 4. WAW Hazard
    VFROPE_VX    11, 2, 3
    vadd.vv     v11, v2, v2

    li      t0, 1
    la      t1, tohost
    sd      t0, 0(t1)
1:  j       1b

.section .tohost
.align 6
.globl tohost
tohost:     .dword 0
    .globl fromhost
fromhost:   .dword 0

.section .data
.align 4
input_data:
    .half 0x0010, 0x0020, 0x0030, 0x0040
    .half 0x0050, 0x0060, 0x0070, 0x0080
