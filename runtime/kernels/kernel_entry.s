.section .text._start
.global _start

_start:
    /* Set stack pointer to top of DTCM (0x00018000) */
    li sp, 0x18000

    /* Call the kernel main logic */
    call coral_kernel_main

    /* Signal completion to Coral NPU hardware / simulator via ebreak */
    j halt

.global trap_handler
trap_handler:
    j halt

halt:
    ebreak
    j halt
