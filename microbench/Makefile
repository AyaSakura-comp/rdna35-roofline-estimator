ROCM_PATH ?= /opt/rocm
HIPCC     ?= $(ROCM_PATH)/bin/hipcc
ARCH      ?= gfx1151
FLAGS     ?= -O3 --offload-arch=$(ARCH) --rocm-path=$(ROCM_PATH) -isystem $(ROCM_PATH)/include

export ROCM_PATH

BINS = calibrate_gfx1151 calibrate_v2 test_gtt_atomics

.PHONY: all clean run

all: $(BINS)

calibrate_gfx1151: calibrate_gfx1151.hip
	$(HIPCC) $(FLAGS) $< -o $@

calibrate_v2: calibrate_v2.hip
	$(HIPCC) $(FLAGS) $< -o $@

test_gtt_atomics: test_gtt_atomics.hip
	$(HIPCC) $(FLAGS) $< -o $@

run: all
	LD_LIBRARY_PATH=$(ROCM_PATH)/lib ./calibrate_gfx1151
	LD_LIBRARY_PATH=$(ROCM_PATH)/lib ./calibrate_v2
	LD_LIBRARY_PATH=$(ROCM_PATH)/lib ./test_gtt_atomics

clean:
	rm -f $(BINS)
