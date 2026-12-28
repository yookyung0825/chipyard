ENTRY(_start)
MEMORY { dram (rwx) : ORIGIN = 0x80000000, LENGTH = 256M }

SECTIONS {
  . = ORIGIN(dram);

  .text : {
    KEEP(*(.text._start))
    *(.text .text.*)
    *(.rodata .rodata.*)
  } > dram

  . = ALIGN(16);
  .data : { *(.data .data.*) } > dram

  . = ALIGN(16);
  .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) } > dram

  . = ALIGN(8);
  .tohost   : { KEEP(*(.tohost))   } > dram

  . = ALIGN(8);
  .fromhost : { KEEP(*(.fromhost)) } > dram
}
