#!/usr/bin/env python3

import sys
print(f"Python version: {sys.version}")

try:
    import numpy as np
    print("numpy imported successfully")

    # 测试基本numpy操作
    arr = np.array([1, 2, 3])
    print(f"Created array: {arr}")

    import matplotlib.pyplot as plt
    print("matplotlib imported successfully")

    import pandas as pd
    print(f"pandas version: {pd.__version__}")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()