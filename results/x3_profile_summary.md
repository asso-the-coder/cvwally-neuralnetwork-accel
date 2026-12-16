| config | git_commit | git_dirty |
| --- | --- | --- |
| X3 | 02b1f4fe8cceb174810b26941a4f2542a6694f66 | False |

| scope | metric | value |
| --- | --- | --- |
| inference / validation | instret_invoke | 939570926 |
| inference / validation | total_macs | 385187552 |
| inference / validation | mac_per_instr | 0.4099611230413913 |
| inference / validation | instr_per_mac | 2.4392556849812217 |
| inference / validation | histogram_total | 983865007 |
| inference / validation | instret_end | 983810048 |
| inference / validation | post_counter_tail | 54952 |
| inference / validation | csr_serialization_retries | 7 |
| inference / validation | whole_program_instret | 983865000 |
| inference / validation | text_size | 5677732 |
| inference / validation | linked_text_size | 88772 |
| inference / validation | data_size | 248 |
| inference / validation | bss_size | 71565952 |
| inference / validation | profiled_instret_invoke | 939573102 |
| inference / validation | per_op_instret_sum | 939569932 |
| inference / validation | profiled_minus_op_sum | 3170 |
| inference / validation | profiled_minus_headline | 2176 |
| inference / validation | op_sum_minus_headline | -994 |
| inference / validation | profiler_overhead_fraction | 2.31595075984716e-06 |
| inference / validation | spike_histogram_wall_seconds | 37.48555125700659 |
| inference / validation | spike_profiled_wall_seconds | 11.604785865027225 |
| inference / validation | instret_setup | 29542302 |
| inference / validation | rqnt_layers | 49 |
| inference / validation | rqnt_scalar_layers | 0 |
| inference / validation | rqnt_table_bytes | 167816 |
| inference / validation | qmac8_count | 42477184 |
| inference / validation | rqnt_count | 6337288 |
| inference / validation | lp_setup_count | 12232072 |
| whole program | dyn_instr | 983865007 |
| whole program | dyn_loads | 250992652 |
| whole program | dyn_stores | 11498754 |
| whole program | dyn_memory_instructions | 262491406 |
| whole program | mem_instr_share | 0.26679616017688085 |
| whole program | loads_stores_per_mac | 0.6814638859357532 |
| whole program | mul_share | 0.06706120304164857 |
| whole program | branch_share | 0.08134992547814032 |
| whole program | custom_count | 61046544 |
| whole program | compressed_count | 437933736 |
| whole program | compressed_fraction | 0.44511567428884075 |
| kernel functions | dyn_instr | 939177241 |
| kernel functions | dyn_loads | 239496299 |
| kernel functions | dyn_stores | 10192227 |
| kernel functions | dyn_memory_instructions | 249688526 |
| kernel functions | mem_instr_share | 0.2658587911842297 |
| kernel functions | loads_stores_per_mac | 0.6482258440168908 |
| kernel functions | mul_share | 0.06998485603208947 |
| kernel functions | branch_share | 0.07195968987498069 |
| kernel functions | custom_count | 61046544 |
| kernel functions | compressed_count | 414506196 |
| kernel functions | compressed_fraction | 0.4413503414527482 |

| type | conv_kind | count | macs | instret | share | instr_per_mac |
| --- | --- | --- | --- | --- | --- | --- |
| CONV_2D | 1x1 | 32 | 338537472 | 335566224 | 0.35714754209726196 | 0.9912232817760275 |
| DEPTHWISE_CONV_2D | - | 16 | 34532064 | 331220152 | 0.35252196055310236 | 9.591669701527254 |
| CONV_2D | kxk | 1 | 10838016 | 246970156 | 0.2628535826262936 | 22.787395405210695 |
| ADD | - | 9 | 0 | 23034616 | 0.024516044521674697 |  |
| FULLY_CONNECTED | - | 1 | 1280000 | 977501 | 0.0010403671602765827 | 0.76367265625 |
| QUANTIZE | - | 2 | 0 | 909513 | 0.0009680066384020431 |  |
| SOFTMAX | - | 1 | 0 | 447400 | 0.0004761736995744691 |  |
| AVERAGE_POOL_2D | - | 1 | 0 | 436506 | 0.00046457907220932767 |  |
| RESHAPE | - | 1 | 0 | 7864 | 8.369758545940154e-06 |  |

| scope | category | count | share |
| --- | --- | --- | --- |
| whole program | load | 250992652 | 0.25510883120574285 |
| whole program | store | 11498754 | 0.011687328971138009 |
| whole program | mul | 65979171 | 0.06706120304164857 |
| whole program | div | 490949 | 0.0004990003674355703 |
| whole program | branch | 80037345 | 0.08134992547814032 |
| whole program | jump | 7275207 | 0.007394517487905736 |
| whole program | alu | 506544371 | 0.514851496288657 |
| whole program | csr/system | 14 | 1.4229594406135841e-08 |
| whole program | custom | 61046544 | 0.06204768292973754 |
| whole program | other | 0 | 0.0 |
| kernel functions | load | 239496299 | 0.2550064977564762 |
| kernel functions | store | 10192227 | 0.010852293427753538 |
| kernel functions | mul | 65728184 | 0.06998485603208947 |
| kernel functions | div | 402755 | 0.00042883811746881974 |
| kernel functions | branch | 67582903 | 0.07195968987498069 |
| kernel functions | jump | 6065731 | 0.006458558337232961 |
| kernel functions | alu | 488662598 | 0.5203092416077829 |
| kernel functions | csr/system | 0 | 0.0 |
| kernel functions | custom | 61046544 | 0.06500002484621537 |
| kernel functions | other | 0 | 0.0 |

| name | dyn_instr | share | size_bytes |
| --- | --- | --- | --- |
| cvw::Conv1x1(tflite::micro::ConvParams const&, int const*, int const*, tflite::micro::RuntimeShape const&, signed char const*, tflite::micro::RuntimeShape const&, signed char const*, int const*, tflite::micro::RuntimeShape const&, signed char*, unsigned long const*) | 335547440 | 0.3410502839440858 | 480 |
| cvw::Depthwise(tflite::micro::DepthwiseParams const&, int const*, int const*, tflite::micro::RuntimeShape const&, signed char const*, tflite::micro::RuntimeShape const&, signed char const*, int const*, tflite::micro::RuntimeShape const&, signed char*, unsigned long const*) | 331209848 | 0.3366415571684216 | 942 |
| tflite::micro::reference_integer_ops::ConvPerChannel(tflite::micro::ConvParams const&, int const*, int const*, tflite::micro::RuntimeShape const&, signed char const*, tflite::micro::RuntimeShape const&, signed char const*, tflite::micro::RuntimeShape const&, int const*, tflite::micro::RuntimeShape const&, signed char*) [clone .isra.0] | 232239894 | 0.23604853546742718 | 768 |
| tflite::micro::EvalAddQuantized(tflite::micro::TfLiteContext*, tflite::micro::TfLiteNode*, tflite::micro::TfLiteAddParams*, tflite::micro::OpDataAdd const*, tflite::micro::TfLiteEvalTensor const*, tflite::micro::TfLiteEvalTensor const*, tflite::micro::TfLiteEvalTensor*) | 23025049 | 0.02340265060367169 | 3980 |
| cvw::FoldBias(int, int, int, signed char const*, int const*, int*) | 17874052 | 0.01816717931101294 | 116 |
| tflite::micro::MultiplyByQuantizedMultiplier(int, int, int) | 14729522 | 0.014971080275446772 | 140 |
| htif_putchar | 11111916 | 0.011294146982503668 | 32 |
| __muldf3 | 3560316 | 0.0036187037598339952 | 1188 |
| _start | 2097483 | 0.002131880883126073 | 68 |
| __divdf3 | 1865996 | 0.0018965975888194182 | 1088 |

| rank | type | conv_kind | instret | share |
| --- | --- | --- | --- | --- |
| 1 | CONV_2D | 1x1 | 335566224 | 0.35714754209726196 |
| 2 | DEPTHWISE_CONV_2D | - | 331220152 | 0.35252196055310236 |
| 3 | CONV_2D | kxk | 246970156 | 0.2628535826262936 |

| rank | name | dyn_instr | share |
| --- | --- | --- | --- |
| 1 | cvw::Conv1x1(tflite::micro::ConvParams const&, int const*, int const*, tflite::micro::RuntimeShape const&, signed char const*, tflite::micro::RuntimeShape const&, signed char const*, int const*, tflite::micro::RuntimeShape const&, signed char*, unsigned long const*) | 335547440 | 0.3410502839440858 |
| 2 | cvw::Depthwise(tflite::micro::DepthwiseParams const&, int const*, int const*, tflite::micro::RuntimeShape const&, signed char const*, tflite::micro::RuntimeShape const&, signed char const*, int const*, tflite::micro::RuntimeShape const&, signed char*, unsigned long const*) | 331209848 | 0.3366415571684216 |
| 3 | tflite::micro::reference_integer_ops::ConvPerChannel(tflite::micro::ConvParams const&, int const*, int const*, tflite::micro::RuntimeShape const&, signed char const*, tflite::micro::RuntimeShape const&, signed char const*, tflite::micro::RuntimeShape const&, int const*, tflite::micro::RuntimeShape const&, signed char*) [clone .isra.0] | 232239894 | 0.23604853546742718 |
