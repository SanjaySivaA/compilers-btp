ENTRY(_start)

MEMORY
{
  ITCM (rx)  : ORIGIN = 0x00000000, LENGTH = 8K
  DTCM (rw)  : ORIGIN = 0x00010000, LENGTH = 32K
}

SECTIONS
{
    .text : {
        *(.text._start)
        *(.text*)
        *(.rodata*)
        . = ALIGN(4);
        ASSERT(. <= 0x00002000, "Error: Text section overflows 8KB Coral NPU ITCM!");
    } > ITCM

    .dtcm_dispatch : {
        *(.dtcm_dispatch)
    } > DTCM

    .dtcm_output : {
        *(.dtcm_output)
    } > DTCM

    .data : {
        *(.data*)
        . = ALIGN(4);
    } > DTCM

    .bss : {
        *(.bss*)
        . = ALIGN(4);
        ASSERT(. <= 0x00018000, "Error: Data/BSS overflows 32KB Coral NPU DTCM!");
    } > DTCM
}
