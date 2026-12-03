# Build the SDK reference logger outside the repository (the HTC SDK is not tracked here).
#   make -C tracker/tools                    # -> ~/.cache/nero_orca/vut_dump
#   make -C tracker/tools VUT_SDK=/path/to/VIVEHub-Linux/sdk OUT=/some/dir
VUT_SDK ?= $(HOME)/Downloads/VIVEHub-Linux/sdk
OUT     ?= $(HOME)/.cache/nero_orca
CXX     ?= g++
CXXFLAGS ?= -std=c++11 -O2 -Wall

$(OUT)/vut_dump: vut_dump.cpp $(VUT_SDK)/lib/libvut_sdk.a
	mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -I$(VUT_SDK)/include -o $@ vut_dump.cpp $(VUT_SDK)/lib/libvut_sdk.a -lpthread

.PHONY: clean
clean:
	rm -f $(OUT)/vut_dump
