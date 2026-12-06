# conv 逆伝播の読み戻し待ちの分解（#4871）

## k=3
- W0 wall: 17815.8 us（min 17808.4・max 17845.0）
- W1 upload_us: 713.1（min 704.0・max 728.6）
- W1 encode_w_us: 23.2（min 23.0・max 23.7）
- W1 encode_x_us: 49.9（min 49.5・max 50.3）
- W1 commit_wait_us: 16916.0（min 16908.4・max 16937.6）
- W1 gpu_busy_us: 16501.8（min 16490.6・max 16522.8）
- W1 host_fixed_us: 413.3（min 412.1・max 416.5）
- W1 readout_us: 91.6（min 90.8・max 94.0）
- W1 host_post_us: 2.2（min 1.9・max 2.5）
- W1 wall_us: 17811.1（min 17799.5・max 17822.1）
- W1 dispatch 数: 132・バッチ数最大: 1
- W2 im2col_x: gpu_busy 560.8・commit_wait 940.5・host_fixed 379.7・encode 2.1・dispatch 1
- W2 dw_gemm: gpu_busy 2568.4・commit_wait 2892.1・host_fixed 327.0・encode 61.1・dispatch 64
- W2 im2col_g_transpose: gpu_busy 377.2・commit_wait 730.0・host_fixed 354.7・encode 9.2・dispatch 1
- W2 bias_dw_reduce: gpu_busy 10046.4・commit_wait 10336.9・host_fixed 290.8・encode 10.4・dispatch 1
- W2 dx_gemm: gpu_busy 2347.1・commit_wait 2628.2・host_fixed 284.9・encode 58.1・dispatch 64
- W2 col2im: gpu_busy 618.5・commit_wait 969.3・host_fixed 350.9・encode 9.1・dispatch 1
- F0 commit_wait: 157.0・F1 commit_wait: 503.8（深さ 132）
- 比: host_fixed/commit_wait=0.02・gpu_busy/commit_wait=0.98・最大段 bias_dw_reduce の割合=0.61・転送/wall=0.05
- 振り分け: カーネル改善（bias_dw_reduce） を最優先

## k=5
- W0 wall: 21279.5 us（min 21275.9・max 21325.0）
- W1 upload_us: 714.1（min 705.0・max 715.5）
- W1 encode_w_us: 23.7（min 23.5・max 23.8）
- W1 encode_x_us: 50.0（min 49.8・max 50.6）
- W1 commit_wait_us: 20395.0（min 20354.3・max 20429.0）
- W1 gpu_busy_us: 19981.6（min 19929.4・max 20007.2）
- W1 host_fixed_us: 414.2（min 410.5・max 418.1）
- W1 readout_us: 95.4（min 95.0・max 102.3）
- W1 host_post_us: 3.2（min 3.1・max 3.6）
- W1 wall_us: 21296.5（min 21242.2・max 21311.2）
- W1 dispatch 数: 132・バッチ数最大: 1
- W2 im2col_x: gpu_busy 924.4・commit_wait 1270.8・host_fixed 346.3・encode 2.1・dispatch 1
- W2 dw_gemm: gpu_busy 3911.8・commit_wait 4253.7・host_fixed 339.8・encode 61.8・dispatch 64
- W2 im2col_g_transpose: gpu_busy 374.0・commit_wait 732.9・host_fixed 357.2・encode 11.2・dispatch 1
- W2 bias_dw_reduce: gpu_busy 10181.3・commit_wait 10463.5・host_fixed 290.8・encode 10.5・dispatch 1
- W2 dx_gemm: gpu_busy 3633.5・commit_wait 3914.3・host_fixed 286.9・encode 58.8・dispatch 64
- W2 col2im: gpu_busy 968.1・commit_wait 1274.7・host_fixed 309.0・encode 11.0・dispatch 1
- F0 commit_wait: 158.3・F1 commit_wait: 506.2（深さ 132）
- 比: host_fixed/commit_wait=0.02・gpu_busy/commit_wait=0.98・最大段 bias_dw_reduce の割合=0.51・転送/wall=0.04
- 振り分け: カーネル改善（bias_dw_reduce） を最優先

## k=7
- W0 wall: 24575.9 us（min 24516.1・max 24716.8）
- W1 upload_us: 722.3（min 716.3・max 731.2）
- W1 encode_w_us: 24.6（min 24.0・max 26.9）
- W1 encode_x_us: 50.3（min 49.2・max 52.4）
- W1 commit_wait_us: 23772.5（min 23725.9・max 23785.8）
- W1 gpu_busy_us: 23364.3（min 23320.7・max 23370.5）
- W1 host_fixed_us: 411.4（min 405.0・max 415.4）
- W1 readout_us: 100.3（min 95.8・max 100.9）
- W1 host_post_us: 4.5（min 4.3・max 5.1）
- W1 wall_us: 24684.0（min 24619.7・max 24692.2）
- W1 dispatch 数: 132・バッチ数最大: 1
- W2 im2col_x: gpu_busy 1287.2・commit_wait 1617.1・host_fixed 330.1・encode 2.1・dispatch 1
- W2 dw_gemm: gpu_busy 5130.4・commit_wait 5462.6・host_fixed 333.0・encode 61.6・dispatch 64
- W2 im2col_g_transpose: gpu_busy 371.3・commit_wait 729.0・host_fixed 357.5・encode 11.2・dispatch 1
- W2 bias_dw_reduce: gpu_busy 10320.8・commit_wait 10612.0・host_fixed 293.5・encode 10.5・dispatch 1
- W2 dx_gemm: gpu_busy 4936.8・commit_wait 5238.0・host_fixed 297.5・encode 58.2・dispatch 64
- W2 col2im: gpu_busy 1318.9・commit_wait 1620.7・host_fixed 304.3・encode 11.2・dispatch 1
- F0 commit_wait: 170.6・F1 commit_wait: 497.5（深さ 132）
- 比: host_fixed/commit_wait=0.02・gpu_busy/commit_wait=0.98・最大段 bias_dw_reduce の割合=0.44・転送/wall=0.03
- 振り分け: カーネル改善（bias_dw_reduce） を最優先

W0 wall の和 63.7 ms（§14.2 の 58.1 ms・§14.3 の約 51 ms と突き合わせ）
