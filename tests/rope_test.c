#include <stdint.h>

/* --- vfrope.fvx (funct6=0x12, OPIVX funct3=0x5, opcode=0x57) --- */
#define VFROPE_FUNCT6 0x12u  // 010010b = 0x12
#define OPIVX_FUNCT3  0x5u   // 101b = 0x5
#define OPCODE_VEC    0x57u
#define ENCODE_VFROPE_FVX(vd,vs2,rs1,vm) \
  ( ((VFROPE_FUNCT6 & 0x3fu) << 26) | ((vm & 1u) << 25) | \
    ((vs2 & 0x1fu) << 20) | ((rs1 & 0x1fu) << 15) | \
    ((OPIVX_FUNCT3 & 7u) << 12) | ((vd & 0x1fu) << 7) | OPCODE_VEC )

#define VROPE_FVX_INSN ENCODE_VFROPE_FVX(3, 2, 3, 1) /* v3, v2, x3, vm=1 */

extern char _stack_top[];
asm(
  ".section .text._start\n"
  ".globl _start\n"
  "_start:\n"
  "  la sp, _stack_top\n"
  "  j  main\n"
);

/* test data */
uint16_t x_data[8] = {1,2,3,4,5,6,7,8};
uint16_t y_data[8];

int main(void) {
  /* VL=8, SEW=16 */
  asm volatile("li t0, 8\n\tvsetvli zero, t0, e16, m1, ta, ma" ::: "t0");

  /* v2 <- x_data */
  asm volatile("vle16.v v2, (%0)" :: "r"(x_data) : "memory");

  asm volatile("fence iorw, iorw");

  /* rs1(x3) = idx(0) */
  asm volatile("li x3, 0" ::: "memory");

  /* m=65 -> CSR(0xBC0) */
  uint64_t m_value = 65;
  asm volatile("csrw 0xBC0, %0" :: "r"(m_value) : "memory");

  asm volatile("fence iorw, iorw; nop; nop" ::: "memory");

  /* vfrope.fvx v3, v2, x3 */
  asm volatile(".word %0" :: "i"(VROPE_FVX_INSN) : "memory");

  /* y_data <- v3 */
  asm volatile("vse16.v v3, (%0)" :: "r"(y_data) : "memory");

  for (;;);
}
