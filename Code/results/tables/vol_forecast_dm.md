Diebold-Mariano on QLIKE, network vs benchmark. QLIKE_ratio < 1 and DM < 0: the network is better. p_holm: Holm-corrected over every pair in this table.

|   horizon | network                | benchmark         |   QLIKE_ratio |      DM |      p |   p_holm |
|----------:|:-----------------------|:------------------|--------------:|--------:|-------:|---------:|
|         5 | LSTM / returns         | HAR-RV            |        1.2083 |  1.9456 | 0.052  |   1      |
|         5 | LSTM / returns         | Naive (22-day RV) |        1.0586 |  0.6857 | 0.493  |   1      |
|         5 | LSTM / returns         | GJR-GARCH         |        1.1183 |  1.8235 | 0.0685 |   1      |
|         5 | LSTM / returns         | Markov-switching  |        1.2179 |  1.5088 | 0.1317 |   1      |
|         5 | LSTM / returns         | GARCH(1,1)        |        1.2677 |  2.2969 | 0.0218 |   0.8511 |
|         5 | GRU / returns          | HAR-RV            |        1.2712 |  1.8305 | 0.0675 |   1      |
|         5 | GRU / returns          | Naive (22-day RV) |        1.1137 |  0.8782 | 0.38   |   1      |
|         5 | GRU / returns          | GJR-GARCH         |        1.1764 |  1.8673 | 0.0621 |   1      |
|         5 | GRU / returns          | Markov-switching  |        1.2812 |  1.5974 | 0.1105 |   1      |
|         5 | GRU / returns          | GARCH(1,1)        |        1.3335 |  2.1021 | 0.0358 |   1      |
|         5 | LSTM / returns_vix_reg | HAR-RV            |        1.011  |  0.1808 | 0.8566 |   1      |
|         5 | LSTM / returns_vix_reg | Naive (22-day RV) |        0.8857 | -1.5402 | 0.1238 |   1      |
|         5 | LSTM / returns_vix_reg | GJR-GARCH         |        0.9356 | -1.8746 | 0.0611 |   1      |
|         5 | LSTM / returns_vix_reg | Markov-switching  |        1.019  |  0.2283 | 0.8195 |   1      |
|         5 | LSTM / returns_vix_reg | GARCH(1,1)        |        1.0606 |  0.9142 | 0.3608 |   1      |
|         5 | GRU / returns_vix_reg  | HAR-RV            |        1.1228 |  1.223  | 0.2216 |   1      |
|         5 | GRU / returns_vix_reg  | Naive (22-day RV) |        0.9837 | -0.1647 | 0.8692 |   1      |
|         5 | GRU / returns_vix_reg  | GJR-GARCH         |        1.0392 |  0.6967 | 0.4861 |   1      |
|         5 | GRU / returns_vix_reg  | Markov-switching  |        1.1317 |  1.0522 | 0.2929 |   1      |
|         5 | GRU / returns_vix_reg  | GARCH(1,1)        |        1.178  |  1.6524 | 0.0988 |   1      |
|        20 | LSTM / returns         | HAR-RV            |        1.2708 |  2.29   | 0.0222 |   0.8511 |
|        20 | LSTM / returns         | Naive (22-day RV) |        0.9351 | -0.6302 | 0.5287 |   1      |
|        20 | LSTM / returns         | GJR-GARCH         |        1.1143 |  1.3923 | 0.1641 |   1      |
|        20 | LSTM / returns         | Markov-switching  |        1.3444 |  1.892  | 0.0588 |   1      |
|        20 | LSTM / returns         | GARCH(1,1)        |        1.3124 |  2.5832 | 0.0099 |   0.397  |
|        20 | GRU / returns          | HAR-RV            |        1.2004 |  1.7425 | 0.0817 |   1      |
|        20 | GRU / returns          | Naive (22-day RV) |        0.8833 | -1.1943 | 0.2326 |   1      |
|        20 | GRU / returns          | GJR-GARCH         |        1.0526 |  0.7805 | 0.4353 |   1      |
|        20 | GRU / returns          | Markov-switching  |        1.2699 |  1.5102 | 0.1313 |   1      |
|        20 | GRU / returns          | GARCH(1,1)        |        1.2397 |  2.0532 | 0.0403 |   1      |
|        20 | LSTM / returns_vix_reg | HAR-RV            |        1.1808 |  1.9065 | 0.0569 |   1      |
|        20 | LSTM / returns_vix_reg | Naive (22-day RV) |        0.8689 | -1.256  | 0.2094 |   1      |
|        20 | LSTM / returns_vix_reg | GJR-GARCH         |        1.0354 |  0.5738 | 0.5662 |   1      |
|        20 | LSTM / returns_vix_reg | Markov-switching  |        1.2491 |  1.6786 | 0.0935 |   1      |
|        20 | LSTM / returns_vix_reg | GARCH(1,1)        |        1.2194 |  2.1919 | 0.0286 |   1      |
|        20 | GRU / returns_vix_reg  | HAR-RV            |        1.0337 |  0.6029 | 0.5467 |   1      |
|        20 | GRU / returns_vix_reg  | Naive (22-day RV) |        0.7607 | -2.1847 | 0.0291 |   1      |
|        20 | GRU / returns_vix_reg  | GJR-GARCH         |        0.9065 | -1.2223 | 0.2219 |   1      |
|        20 | GRU / returns_vix_reg  | Markov-switching  |        1.0936 |  0.9055 | 0.3654 |   1      |
|        20 | GRU / returns_vix_reg  | GARCH(1,1)        |        1.0676 |  1.0606 | 0.2891 |   1      |
