CC = gcc
CFLAGS ?= -std=c11 -O3 -march=broadwell -Wall -Wextra
LDLIBS ?= -lm

.PHONY: all check clean

all: libsobel.a

libsobel.a: kernel.o microkernel.o
	$(AR) rcs $@ $^

kernel.o: kernel.c kernel.h microkernel.h Makefile
microkernel.o: microkernel.c microkernel.h Makefile
kernel_driver.o: kernel_driver.c kernel.h Makefile

kernel_driver: kernel_driver.o libsobel.a
	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

check: kernel_driver
	./kernel_driver check

clean:
	$(RM) kernel.o microkernel.o kernel_driver.o libsobel.a kernel_driver
