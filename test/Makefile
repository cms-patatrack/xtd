# Copyright 2026 European Organization for Nuclear Research (CERN)
# Authors: Andrea Bocci <andrea.bocci@cern.ch>, Aurora Perego <aurora.perego@cern.ch>, Simone Balducci <simone.balducci@cern.ch>, Patrick Kopper <patrick.kopper@cern.ch>
# SPDX-License-Identifier: MPL-2.0

.DELETE_ON_ERROR:

.PHONY: all
all: run

.PHONY: build
build:

.PHONY: run
run: build

.PHONY: clean
clean:
	rm -rf tmp/ bin/

.PHONY: distclean
distclean: clean
	rm -rf external/

# makefile tricks
define newline


endef

space := $() $()
comma := $(),$()

# C++ standard for host (CPU) code; device code is always C++20
CXX_STD := c++20
DEVICE_STD := -std=$(CXX_STD)

# compilation flags used by all compilers and backends
COMMON_FLAGS := -O2 -g

# Catch2 needs -Wno-unused-variable
# mpfr::real needs -Wno-unused-parameter -Wno-self-assign-overloaded
HOST_CXXFLAGS := -march=native -Wall -Wextra -Werror -Wno-unused-variable -Wno-unused-parameter -Wno-self-assign-overloaded -fPIC

# Compiler flags supported by GCC but not by the LLVM-based compilers (clang, hipcc, icpx, etc.)
LLVM_UNSUPPORTED_CXXFLAGS := --param vect-max-version-for-alias-checks=50 -Werror=format-contains-nul -Wno-non-template-friend -Werror=return-local-addr -Werror=unused-but-set-variable

# Default compiler configuration
USE_CLANG ?= 0

ifeq ($(USE_CLANG),1)
	# clang
  CXX := clang++
  CXXFLAGS := -std=$(CXX_STD) $(filter-out $(LLVM_UNSUPPORTED_CXXFLAGS),$(COMMON_FLAGS) $(CPU_FLAGS) $(HOST_CXXFLAGS))
else
	# gcc
  CXX := g++
  CXXFLAGS := -std=$(CXX_STD) $(COMMON_FLAGS) $(CPU_FLAGS) $(HOST_CXXFLAGS)
endif
LDFLAGS       := $(COMMON_FLAGS)
CPU_LDFLAGS   := -lm

CXX_TOOLCHAIN := $(abspath $(dir $(shell which $(CXX)))/..)
CXX_TARGET    := $(shell $(CXX) -dumpmachine)
$(info Using $(CXX) host compiler installation at $(CXX_TOOLCHAIN) for target $(CXX_TARGET))

# CUDA
CUDA_BASE := /usr/local/cuda
# default to the list of all supported major architectures
CUDA_ARCH := 80 90 100 120
ifeq ($(wildcard $(CUDA_BASE)/bin/nvcc),)
  # CUDA platform not found
  $(info Cannot find an NVIDIA CUDA installation at $(CUDA_BASE), the CUDA tests will not be built.)
  override CUDA_BASE :=
else
  # CUDA platform at $(CUDA_BASE)
  $(info Using NVIDIA CUDA installation at $(CUDA_BASE), $(strip $(shell $(CUDA_BASE)/bin/nvcc --version | grep release | cut -d, -f2-)))
  CUDA_CXX     := $(CUDA_BASE)/bin/nvcc
  CUDA_LIBDIR   := $(CUDA_BASE)/lib64
  # detect the architecture of the NVIDIA GPUs in the system
  CUDA_DETECTED_ARCH := $(shell $(CUDA_BASE)/bin/__nvcc_device_query 2> /dev/null)
  ifneq ($(CUDA_DETECTED_ARCH),)
    CUDA_ARCH := $(CUDA_DETECTED_ARCH)
  endif
  CUDA_HOST_CXX := g++
	CUDA_DEVICE_STD ?= -std=$(CXX_STD)
  CUDA_CXXFLAGS := $(CUDA_DEVICE_STD) $(COMMON_FLAGS) $(foreach ARCH,$(CUDA_ARCH),-gencode arch=compute_$(ARCH),code=[sm_$(ARCH),compute_$(ARCH)]) -Wno-deprecated-gpu-targets -Xcudafe --diag_suppress=esa_on_defaulted_function_ignored --prec-div true --prec-sqrt true --fmad true --expt-relaxed-constexpr --extended-lambda --generate-line-info --source-in-ptx --display-error-number --threads $(words $(CUDA_ARCH)) -ccbin $(CUDA_HOST_CXX) --compiler-options '$(HOST_CXXFLAGS)' -I$(CUDA_BASE)/include
  CUDA_LDFLAGS  := -L$(CUDA_LIBDIR) -L$(CUDA_LIBDIR)/stubs -lcudart -lcudadevrt -lnvidia-ml -Wl,-rpath,$(CUDA_LIBDIR) $(LDFLAGS)

  # Make sure the tests can find the CUDA libraries
  export LD_LIBRARY_PATH := $(CUDA_LIBDIR):$(LD_LIBRARY_PATH)
endif

# ROCm
ROCM_BASE := /opt/rocm
# default to the list of all supported architectures
ROCM_ARCH := gfx900 gfx906 gfx908 gfx90a gfx942 gfx1030 gfx1100 gfx1101 gfx1200 gfx1201
ifeq ($(wildcard $(ROCM_BASE)/lib/libhsa-runtime64.so),)
  # ROCm platform not found
  $(info Cannot find an AMD ROCm installation at $(ROCM_BASE), the ROCm tests will not be built.)
  override ROCM_BASE :=
else
  # ROCm platform at $(ROCM_BASE)
  $(info Using AMD ROCm installation at $(ROCM_BASE), version $(strip $(shell $(ROCM_BASE)/bin/hipcc --version | grep 'HIP version' | cut -d: -f2-)))
  ROCM_LIBDIR := $(ROCM_BASE)/lib
  # detect the architecture of the AMD GPUs in the system
  ROCM_DETECTED_ARCH := $(shell $(ROCM_BASE)/lib/llvm/bin/amdgpu-arch 2> /dev/null | sort -u)
  ifneq ($(ROCM_DETECTED_ARCH),)
    ROCM_ARCH := $(ROCM_DETECTED_ARCH)
  endif
  ROCM_CXX     := $(ROCM_BASE)/bin/hipcc
  ROCM_CXXFLAGS := $(filter-out $(LLVM_UNSUPPORTED_CXXFLAGS) -std=%,$(CXXFLAGS)) $(DEVICE_STD) $(foreach ARCH,$(ROCM_ARCH),--offload-arch=$(ARCH)) -fhip-fp32-correctly-rounded-divide-sqrt --target=$(CXX_TARGET) --gcc-toolchain=$(CXX_TOOLCHAIN) -I$(ROCM_BASE)/include/hip
  ROCM_LDFLAGS  := -L$(ROCM_LIBDIR) -lamdhip64 -lrocm_smi64 -Wl,-rpath,$(ROCM_LIBDIR) $(LDFLAGS)

  # Make sure the tests can find the ROCm libraries
  export LD_LIBRARY_PATH := $(ROCM_LIBDIR):$(LD_LIBRARY_PATH)
endif

# Intel oneAPI
# look for the oneAPI installation in
#   - the directory specified by ONEAPI_BASE, if set; for example calling:
#       make ONEAPI_BASE=/opt/intel/oneapi
#   - the directory specified by ONEAPI_ROOT, if set; this is usually set by
#       . /opt/intel/oneapi/setvars.sh
#   - /opt/intel/oneapi; this is the default value

# if ONEAPI_BASE is set and not empty, check if it points to a valid oneAPI installation
ifneq ($(ONEAPI_BASE),)
  ifneq ($(wildcard $(ONEAPI_BASE)/setvars.sh),)
    # found Intel oneAPI at $(ONEAPI_BASE)
    $(info Using Intel oneAPI installation at $(ONEAPI_BASE))
  else
    # Intel oneAPI not found at $(ONEAPI_BASE), set ONEAPI_BASE to an empty value
    $(info Cannot find an Intel oneAPI installation at $(ONEAPI_BASE), the oneAPI tests will not be built.)
    override ONEAPI_BASE :=
  endif
endif

# if ONEAPI_BASE is not set (not just empty) and ONEAPI_ROOT is set and not empty, check if it points to a valid oneAPI installation
ifeq ($(origin ONEAPI_BASE), undefined)
  ifdef ONEAPI_ROOT
    ifneq ($(wildcard $(ONEAPI_ROOT)/setvars.sh),)
      # found Intel oneAPI at $(ONEAPI_ROOT)
      ONEAPI_BASE := $(ONEAPI_ROOT)
      $(info Using Intel oneAPI installation at $(ONEAPI_BASE), version $(strip $(shell $(ONEAPI_BASE)/compiler/latest/bin/icpx --version | sed -n -e's#Intel(R) oneAPI DPC++/C++ Compiler##p')))
    endif
  endif
endif

# if ONEAPI_BASE is not set (not just empty), look for a valid oneAPI installation at /opt/intel/oneapi
ifeq ($(origin ONEAPI_BASE), undefined)
  ifneq ($(wildcard /opt/intel/oneapi/setvars.sh),)
    # found Intel oneAPI at /opt/intel/oneapi
    ONEAPI_BASE := /opt/intel/oneapi
    $(info Using Intel oneAPI installation at $(ONEAPI_BASE))
  endif
endif

# if ONEAPI_BASE is set and not empty, check if the environment has been setup
ifneq ($(ONEAPI_BASE),)
  ifeq ($(shell which sycl-ls 2> /dev/null),)
    # Intel oneAPI environment not setup
    $(info The Intel oneAPI environment has not been setup. Please run:$(newline)    . $(ONEAPI_BASE)/setvars.sh$(newline)before running make.$(newline)Alternatively, disable oneAPI detection setting ONEAPI_BASE to an empty value, for eample:$(newline)    make ONEAPI_BASE=$(newline))
    override ONEAPI_BASE :=
  endif
endif
ifneq ($(ONEAPI_BASE),)
  SYCL_BASE         := $(ONEAPI_BASE)/compiler/latest
  SYCL_LIBDIR       := $(SYCL_BASE)/lib
  SYCL_CXX          := $(SYCL_BASE)/bin/icpx
  SYCL_TARGETS      := spir64_x86_64 spir64
  ifdef CUDA_BASE
    ifneq ($(wildcard $(SYCL_LIBDIR)/libur_adapter_cuda.so),)
      # Note: as of oneAPI 2025.2 icpx can target a single CUDA architecture.
      # If the syntax
      #   -fsycl-targets=nvptx64-nvidia-cuda -Xsycl-target-backend=nvptx64-nvidia-cuda --offload-arch=sm_80 -Xsycl-target-backend=nvptx64-nvidia-cuda --offload-arch=sm_90
      # is used, the backend compiler is invoked only once for the first architecture (sm_80), and the others are ignored.
      # If the sytnax
      #   -fsycl-targets=nvidia_gpu_sm_80,nvidia_gpu_sm_90
      # is used, the backend compiler is invoked multiple times, but always for the first architecture (sm_80).
      # See https://github.com/intel/llvm/issues/16424 for some examples.
      #SYCL_TARGETS    += $(foreach SM,$(CUDA_ARCH),nvidia_gpu_sm_$(SM))
      # To avoid inconsistencies, we build the tests only for the first CUDA architecture.
      SYCL_TARGETS    += nvidia_gpu_sm_$(firstword $(CUDA_ARCH))
      SYCL_CUDA_FLAGS := --cuda-path=$(CUDA_BASE)
    endif
  endif
  ifdef ROCM_BASE
    ifneq ($(wildcard $(SYCL_LIBDIR)/libur_adapter_hip.so),)
      # Note: the same issue described above for NVIDIA GPUs applies to AMD GPUs
      #SYCL_TARGETS    += $(foreach GFX,$(ROCM_ARCH),amd_gpu_$(GFX))
      # To avoid inconsistencies, we build the tests only for the first ROCm architecture.
      SYCL_TARGETS    += amd_gpu_$(firstword $(ROCM_ARCH))
      SYCL_ROCM_FLAGS := --rocm-path=$(ROCM_BASE)
    endif
  endif
  SYCL_CXXFLAGS     := $(filter-out $(LLVM_UNSUPPORTED_CXXFLAGS) -std=%,$(CXXFLAGS)) $(DEVICE_STD) -fsycl -fsycl-targets=$(subst $(space),$(comma),$(SYCL_TARGETS)) $(SYCL_CUDA_FLAGS) $(SYCL_ROCM_FLAGS) -fp-model=precise
  SYCL_BUILTINS_LIB := $(shell $(SYCL_CXX) --rtlib=compiler-rt -print-libgcc-file-name 2> /dev/null)
  SYCL_LDFLAGS      := $(LDFLAGS) $(if $(wildcard $(SYCL_BUILTINS_LIB)),$(SYCL_BUILTINS_LIB))

  # Check for Intel GPU existence
  #SYCL_LS := $(shell mktemp)
  #$(shell which sycl-ls > /dev/null 2>&1 && sycl-ls --verbose 2> /dev/null > $(SYCL_LS))
  #SYCL_GPU_TARGET := -fsycl-targets=$(shell echo $$(cat $(SYCL_LS) | grep Architecture | cut -d: -f2 | sort -u | grep intel_gpu) | tr ' ' ',')
  #$(shell rm -f $(SYCL_LS))
  #undefine SYCL_LS

  # Enable double precision floating point emulation for Intel GPUs
  # See https://github.com/intel/compute-runtime/blob/master/opencl/doc/FAQ.md#feature-double-precision-emulation-fp64
  #export IGC_EnableDPEmulation := 1
  #export OverrideDefaultFP64Settings := 1
endif

# xtd
XTD_BASE := $(realpath $(dir $(realpath $(lastword $(MAKEFILE_LIST))))/..)
$(info Using xtd library at $(XTD_BASE))
LIB_CFLAGS  := -I$(XTD_BASE)/include -I$(XTD_BASE)/test
LIB_LDFLAGS :=

# external libraries downloaded and installed locally
EXTERNAL_BASE := $(XTD_BASE)/test/external

# external Catch2 library
CATCH2_INCLUDE := $(EXTERNAL_BASE)/catch2/include/catch.hpp
$(info Using Catch2 library at $(EXTERNAL_BASE)/catch2)
LIB_CFLAGS  += -I$(patsubst %/,%,$(dir $(CATCH2_INCLUDE)))
LIB_LDFLAGS +=

.PHONY: external_catch2
external_catch2: $(CATCH2_INCLUDE)

$(CATCH2_INCLUDE):
	mkdir -p $(dir $@)
	curl -s -S -L https://github.com/catchorg/Catch2/releases/download/v2.13.10/catch.hpp -o $@

# external mpfr::real library
MPFR_REAL_INCLUDE := $(EXTERNAL_BASE)/mpfr_real_v0.0.9-alpha/real.hpp
$(info Using mpfr::real library at $(EXTERNAL_BASE)/mpfr_real_v0.0.9-alpha)
LIB_CFLAGS  += -I$(patsubst %/,%,$(dir $(MPFR_REAL_INCLUDE)))
LIB_LDFLAGS += -lmpfr

.PHONY: external_mpfr_real
external_mpfr_real: $(MPFR_REAL_INCLUDE)

$(MPFR_REAL_INCLUDE):
	mkdir -p $(dir $@)
	curl -s -S -L https://www.chschneider.eu/programming/mpfr_real/mpfr_real_v0.0.9-alpha.tar.gz | tar xz -C $(EXTERNAL_BASE)

bin:
	@mkdir -p bin

tmp:
	@mkdir -p tmp

.PHONY: prereq
prereq: external_catch2 external_mpfr_real bin tmp

$(info -------------------------------------------------------------------------------)

# xtd tests
MODULES := algorithm math stdlib
SUBDIRS := $(foreach MODULE,$(MODULES),$(wildcard $(XTD_BASE)/test/src/$(MODULE)/*/))
TARGETS := $(foreach P,$(patsubst %/,%,$(SUBDIRS)),$(notdir $(patsubst %/,%,$(dir $P)))/$(notdir $P))
$(info Unit tests: $(TARGETS))
$(info -------------------------------------------------------------------------------)

# CPU tests
.PHONY: cpu
cpu: build_cpu run_cpu

build: build_cpu

run: run_cpu

CPU_OBJ := $(foreach TARGET,$(TARGETS),tmp/$(TARGET)_t.cc.o)

tmp/main.cc.o: common/cpu/main.cc | prereq
	$(CXX) $(CXXFLAGS) $(LIB_CFLAGS) -c $< -o $@

bin/test_cpu: tmp/main.cc.o $(CPU_OBJ) | prereq
	$(CXX) $^ $(CPU_LDFLAGS) $(LIB_LDFLAGS) -o $@

.PHONY: build_cpu
build_cpu: bin/test_cpu

.PHONY: run_cpu
run_cpu: bin/test_cpu
	$<

.PHONY: clean_cpu
clean_cpu:
	rm -f tmp/*.cc.o bin/test_cpu

# CUDA tests
ifdef CUDA_BASE
.PHONY: cuda
cuda: build_cuda run_cuda

build: build_cuda

run: run_cuda

CUDA_OBJ := $(foreach TARGET,$(TARGETS),tmp/$(TARGET)_t.cu.o)

tmp/main.cu.o: common/cuda/main.cu | prereq
	$(CUDA_CXX) $(CUDA_CXXFLAGS) $(LIB_CFLAGS) -c $< -o $@

bin/test_cuda: tmp/main.cu.o $(CUDA_OBJ) | prereq
	$(CXX) $^ $(CUDA_LDFLAGS) $(LIB_LDFLAGS) -o $@

.PHONY: build_cuda
build_cuda: bin/test_cuda

.PHONY: run_cuda
run_cuda: bin/test_cuda
	$<

.PHONY: clean_cuda
clean_cuda:
	rm -f tmp/*.cu.o bin/test_cuda
endif

# HIP/ROCm tests
ifdef ROCM_BASE
.PHONY: hip
hip: build_hip run_hip

build: build_hip

run: run_hip

ROCM_OBJ := $(foreach TARGET,$(TARGETS),tmp/$(TARGET)_t.hip.cc.o)

tmp/main.hip.cc.o: common/hip/main.hip.cc | prereq
	$(ROCM_CXX) $(ROCM_CXXFLAGS) $(LIB_CFLAGS) -c $< -o $@

bin/test_hip: tmp/main.hip.cc.o $(ROCM_OBJ) | prereq
	$(ROCM_CXX) $^ $(ROCM_LDFLAGS) $(LIB_LDFLAGS) -o $@

.PHONY: build_hip
build_hip: bin/test_hip

.PHONY: run_hip
run_hip: bin/test_hip
	$<

.PHONY: clean_hip
clean_hip:
	rm -f tmp/*.hip.cc.o bin/test_hip
endif

# oneAPI tests
ifdef ONEAPI_BASE
.PHONY: sycl
sycl: build_sycl run_sycl

build: build_sycl

run: run_sycl

SYCL_OBJ := $(foreach TARGET,$(TARGETS),tmp/$(TARGET)_t.sycl.cc.o)

tmp/main.sycl.cc.o: common/sycl/main.sycl.cc | prereq
	$(SYCL_CXX) $(SYCL_CXXFLAGS) $(LIB_CFLAGS) -c $< -o $@

# SYCL programs must be linked with the Intel® oneAPI DPC++/C++ Compiler
bin/test_sycl: tmp/main.sycl.cc.o $(SYCL_OBJ) | prereq
	$(SYCL_CXX) $(SYCL_CXXFLAGS) $^ $(SYCL_LDFLAGS) $(LIB_LDFLAGS) -o $@

.PHONY: build_sycl
build_sycl: bin/test_sycl

.PHONY: run_sycl
run_sycl: bin/test_sycl
	$<

.PHONY: clean_sycl
clean_sycl:
	rm -f tmp/*.sycl.cc.o bin/test_sycl
endif


define TEST_template
# CPU tests
tmp/$(1)_t.cc.o: src/$(1)/$(notdir $(1))_t.cc | prereq
	@mkdir -p tmp/$(dir $(1))
	$(CXX) $(CXXFLAGS) $(LIB_CFLAGS) -c $$< -o $$@

# CUDA tests
ifdef CUDA_BASE
tmp/$(1)_t.cu.o: src/$(1)/$(notdir $(1))_t.cu | prereq
	@mkdir -p tmp/$(dir $(1))
	$(CUDA_CXX) $(CUDA_CXXFLAGS) $(LIB_CFLAGS) -c $$< -o $$@
endif

# HIP/ROCm tests
ifdef ROCM_BASE
tmp/$(1)_t.hip.cc.o: src/$(1)/$(notdir $(1))_t.hip.cc | prereq
	@mkdir -p tmp/$(dir $(1))
	$(ROCM_CXX) $(ROCM_CXXFLAGS) $(LIB_CFLAGS) -c $$< -o $$@
endif

# oneAPI tests
ifdef ONEAPI_BASE
tmp/$(1)_t.sycl.cc.o: src/$(1)/$(notdir $(1))_t.sycl.cc | prereq
	@mkdir -p tmp/$(dir $(1))
	$(SYCL_CXX) $(SYCL_CXXFLAGS) $(LIB_CFLAGS) -c $$< -o $$@
endif
endef

$(foreach TARGET,$(TARGETS),$(eval $(call TEST_template,$(TARGET))))
