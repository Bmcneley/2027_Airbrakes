CXX      ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wno-missing-braces

subscale_sim: subscale_sim.cpp arduino_shim.h
	$(CXX) $(CXXFLAGS) -o $@ subscale_sim.cpp

clean:
	rm -f subscale_sim sim_log.csv summary.json

.PHONY: clean
