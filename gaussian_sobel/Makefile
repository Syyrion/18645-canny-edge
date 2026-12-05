CC = gcc
CFLAGS = -std=c11 -O3 -march=broadwell -Wall -Wextra
all: pipeline_driver
pipeline_driver: pipeline_driver.c pipeline.c microkernel.c pipeline.h microkernel.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -fopenmp $(filter %.c,$^) $(LDFLAGS) -lm -o $@
pipeline_driver.S: pipeline_driver
	objdump -d $< > $@
.PHONY: all check clean
check: pipeline_driver
	OMP_NUM_THREADS=1 ./pipeline_driver check
	OMP_NUM_THREADS=4 ./pipeline_driver check
clean:
	rm -f pipeline_driver pipeline_driver.S
