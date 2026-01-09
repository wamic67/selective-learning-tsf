import inspect
from basicts.configs import BasicTSForecastingConfig

# 1. 打印构造函数的真实签名
print("--- 构造函数接受的参数 ---")
sig = inspect.signature(BasicTSForecastingConfig.__init__)
print(sig)

# 2. 打印所有参数名
print("\n--- 参数列表 ---")
for name in sig.parameters:
    print(f"- {name}")