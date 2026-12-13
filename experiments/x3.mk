CONFIG_DESC = X2 + hardware loops (lp.setup) in the 1x1 conv, FC and depthwise inner loops
CONFIG_CXXFLAGS = -DNDEBUG -DCVW_DW_B1 -DCVW_OFFSET_FOLD -DCVW_XQMAC -DCVW_RQNT -DCVW_HWLOOP
CONFIG_SPIKE_ARGS = --isa=rv64imc --extlib=$(TOOLS_DIR)/spike/lib/libxqmac.so --extension=xqmac --extension=xhwlp
