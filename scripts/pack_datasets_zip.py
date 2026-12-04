# -*- coding: utf-8 -*-
"""把所有用到的数据集打包为 fedcsl_datasets.zip。

包含：
  HAR/、Epilepsy/（.pt 本地数据）
  Multivariate_ts/（UEA .ts：LSST、FaceDetection、Cricket、DuckDuckGeese、
                    MotorImagery、PEMS-SF）
  CSL/Multivariate_ts/（MAST 基线数据：BasicMotions、Cricket）
"""
import os
import time
import zipfile

SRCS = ["HAR", "Epilepsy", "Multivariate_ts", "CSL/Multivariate_ts"]
OUT = "fedcsl_datasets.zip"


def main() -> None:
    t0 = time.time()
    zf = zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6)
    n = 0
    for s in SRCS:
        if not os.path.isdir(s):
            print(f"[skip] {s} not found")
            continue
        for root, _dirs, files in os.walk(s):
            for f in files:
                p = os.path.join(root, f)
                zf.write(p, p)
                n += 1
    zf.close()
    print(f"{n} files -> {OUT}, {time.time() - t0:.0f}s, "
          f"size {os.path.getsize(OUT) / 1024 / 1024:.0f} MB")


if __name__ == "__main__":
    main()
