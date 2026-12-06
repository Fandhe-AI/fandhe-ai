# conv 逆伝播の GPU 内訳（#4921・現行の常駐経路）

## k=3
- W0 wall: 5007.6 us（min 4903.5・max 6159.0）
- W1 upload_us: 652.9（min 645.4・max 1620.8）
- W1 encode_w_us: 3.7（min 3.7・max 55.5）
- W1 encode_x_us: 34.6（min 34.2・max 48.9）
- W1 commit_wait_us: 3599.7（min 3554.5・max 3652.7）
- W1 gpu_busy_us: 3014.3（min 2993.7・max 3025.8）
- W1 host_fixed_us: 550.8（min 543.2・max 654.5）
- W1 readout_us: 98.1（min 96.4・max 219.1）
- W1 host_db_us: 552.7（min 552.4・max 1609.7）
- W1 host_post_us: 0.0（min 0.0・max 0.8）
- W1 wall_us: 4937.7（min 4923.5・max 7262.8）
- W1 dispatch 数: 5・バッチ数最大: 1
- W2 im2col_x: gpu_busy 573.4・commit_wait 1142.2・host_fixed 560.9・encode 2.4・dispatch 1
- W2 dw_gemm: gpu_busy 813.4・commit_wait 1184.5・host_fixed 371.3・encode 10.5・dispatch 1
- W2 dw_reduce: gpu_busy 236.0・commit_wait 485.2・host_fixed 248.9・encode 9.8・dispatch 1
- W2 dx_gemm: gpu_busy 767.2・commit_wait 1079.5・host_fixed 286.2・encode 2.3・dispatch 1
- W2 col2im: gpu_busy 612.9・commit_wait 934.1・host_fixed 320.5・encode 8.7・dispatch 1
- W2 host_db wall: 552.2 us
- F0 commit_wait: 153.0・F1 commit_wait: 164.7（深さ 5）
- 比: host_fixed/commit_wait=0.15・gpu_busy/commit_wait=0.84・最大段 dw_gemm の割合=0.27・転送/wall=0.15・host_db/W1 wall=0.11
- 振り分け: 単独の支配項なし（比の大きい順: カーネル改善（dw_gemm）=0.84、dispatch の一括化・削減=0.15、案 2（一括 API）または転送の削減=0.15）
- §13 再検討条件 (a): dw_reduce の割合 0.08（>= 0.4 で非該当）
- 突き合わせ: W0 wall 5008 us（§8.3 17816・§18.2 層 B 4800）・Σ W2 gpu_busy 3003 us（§13 推定 3065）

## k=5
- W0 wall: 6811.0 us（min 6799.3・max 9059.0）
- W1 upload_us: 661.5（min 645.8・max 1282.9）
- W1 encode_w_us: 3.6（min 3.5・max 44.1）
- W1 encode_x_us: 34.7（min 34.5・max 45.0）
- W1 commit_wait_us: 5445.7（min 5438.3・max 5501.2）
- W1 gpu_busy_us: 4882.2（min 4855.5・max 4886.2）
- W1 host_fixed_us: 560.9（min 553.1・max 643.8）
- W1 readout_us: 101.3（min 97.7・max 185.2）
- W1 host_db_us: 546.8（min 546.0・max 1531.5）
- W1 host_post_us: 0.0（min 0.0・max 0.7）
- W1 wall_us: 6800.3（min 6790.5・max 8136.0）
- W1 dispatch 数: 5・バッチ数最大: 1
- W2 im2col_x: gpu_busy 934.4・commit_wait 1486.5・host_fixed 553.2・encode 2.2・dispatch 1
- W2 dw_gemm: gpu_busy 1333.3・commit_wait 1677.2・host_fixed 345.2・encode 10.7・dispatch 1
- W2 dw_reduce: gpu_busy 373.2・commit_wait 697.2・host_fixed 328.9・encode 9.8・dispatch 1
- W2 dx_gemm: gpu_busy 1268.1・commit_wait 1550.6・host_fixed 279.5・encode 10.2・dispatch 1
- W2 col2im: gpu_busy 963.9・commit_wait 1267.7・host_fixed 304.7・encode 8.6・dispatch 1
- W2 host_db wall: 552.2 us
- F0 commit_wait: 153.4・F1 commit_wait: 162.2（深さ 5）
- 比: host_fixed/commit_wait=0.10・gpu_busy/commit_wait=0.90・最大段 dw_gemm の割合=0.27・転送/wall=0.11・host_db/W1 wall=0.08
- 振り分け: 単独の支配項なし（比の大きい順: カーネル改善（dw_gemm）=0.90、案 2（一括 API）または転送の削減=0.11、dispatch の一括化・削減=0.10）
- §13 再検討条件 (a): dw_reduce の割合 0.08（>= 0.4 で非該当）
- 突き合わせ: W0 wall 6811 us（§8.3 21280・§18.2 層 B 6900）・Σ W2 gpu_busy 4873 us（§13 推定 4966）

## k=7
- W0 wall: 8611.9 us（min 8578.6・max 8793.5）
- W1 upload_us: 674.7（min 671.0・max 777.5）
- W1 encode_w_us: 3.8（min 3.6・max 19.7）
- W1 encode_x_us: 34.9（min 34.6・max 40.5）
- W1 commit_wait_us: 7217.5（min 7200.8・max 7263.3）
- W1 gpu_busy_us: 6655.9（min 6633.2・max 6671.7）
- W1 host_fixed_us: 558.5（min 548.7・max 568.0）
- W1 readout_us: 103.1（min 92.1・max 105.2）
- W1 host_db_us: 546.8（min 545.8・max 621.0）
- W1 host_post_us: 0.0（min 0.0・max 0.2）
- W1 wall_us: 8586.0（min 8572.1・max 8759.0）
- W1 dispatch 数: 5・バッチ数最大: 1
- W2 im2col_x: gpu_busy 1301.2・commit_wait 1836.5・host_fixed 534.0・encode 2.2・dispatch 1
- W2 dw_gemm: gpu_busy 1794.3・commit_wait 2139.9・host_fixed 347.0・encode 10.8・dispatch 1
- W2 dw_reduce: gpu_busy 513.9・commit_wait 859.4・host_fixed 345.1・encode 9.8・dispatch 1
- W2 dx_gemm: gpu_busy 1731.9・commit_wait 2032.6・host_fixed 300.4・encode 10.2・dispatch 1
- W2 col2im: gpu_busy 1313.5・commit_wait 1617.7・host_fixed 303.7・encode 8.8・dispatch 1
- W2 host_db wall: 552.6 us
- F0 commit_wait: 142.8・F1 commit_wait: 164.6（深さ 5）
- 比: host_fixed/commit_wait=0.08・gpu_busy/commit_wait=0.92・最大段 dw_gemm の割合=0.27・転送/wall=0.09・host_db/W1 wall=0.06
- 振り分け: 単独の支配項なし（比の大きい順: カーネル改善（dw_gemm）=0.92、案 2（一括 API）または転送の削減=0.09、dispatch の一括化・削減=0.08）
- §13 再検討条件 (a): dw_reduce の割合 0.08（>= 0.4 で非該当）
- 突き合わせ: W0 wall 8612 us（§8.3 24576・§18.2 層 B 8300）・Σ W2 gpu_busy 6655 us（§13 推定 6807）

W0 wall の和 20.4 ms（実 step の待ち約 51 ms と突き合わせ）
規則 5: 孤立実行は下限（優先順は参考扱い）。（バッチ分割=False・W0 wall 和=20.4 ms・実 step の待ち約 51 ms）
