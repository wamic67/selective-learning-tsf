### 1.环境配置+git配置
```bash
# 克隆原论文里面demo.py及其他
git clone https://github.com/GestaltCogTeam/selective-learning.git

# 让origin指向我的仓库
git remote set-url origin https://github.com/wamic67/selective-learning-tsf.git

git remote add origin https://github.com/wamic67/selective-learning-tsf.git

git branch -M main

git push -u origin main



#创建环境

conda create -n sl_env python=3.10

conda acivate sl_env

pip install basicts-1.0-py3-none-any.whl

# 后续如果有修改
git status

git add .

git commit -m "xxxxx"

git push origin main

```


### 2.运行程序

注释掉demo.py中下面的部分
```python
est_model_checkpoint_paths = {  
    96: r"E:\AAAProjectPractice\selective-learning\selective-learning\checkpoints\DLinear\ETTh1_100_336_96\8a4e38fd745351734a9629e3b6cd10cf\DLinear_best_val_MAE.pt",  
    192: r"E:\AAAProjectPractice\selective-learning\selective-learning\checkpoints\DLinear\ETTh1_100_336_192\33acbea41c73fa63655a468b544e87e0\DLinear_best_val_MAE.pt",  
    336: r"E:\AAAProjectPractice\selective-learning\selective-learning\checkpoints\DLinear\ETTh1_100_336_336\72a8e2d1a39fc19338867e9bf5de8e0a\DLinear_best_val_MAE.pt",  
    720: r"E:\AAAProjectPractice\selective-learning\selective-learning\checkpoints\DLinear\ETTh1_100_336_720\53bc08913b969f4ad8906c1c49793c45\DLinear_best_val_MAE.pt",  
}  
  
train_main_model(est_model_checkpoint_paths)
```

取消train_est_model()的注释, 得到est_model的权重文件, 然后将权重文件的地址填入上面的est_model_checkpoint_paths 

经过尝试发现, 在RTX 4060 Laptop下:
- bachsize=64时可以让显卡负载到达较高的同时不至于爆显存
- num_epochs = 50时, 已经可以基本达到效果, 同时不至于花费过长的时间


**进而确定后面将固定bachsize**
batchsize=64
num_epochs = 50

详细的结果请看
https://sider.ai/artifact/cba81af3be838a3449ab8431b75ee0384cdc6ca7a7dc6af74f25b718130c386d
### 3.优化unc_mask的计算逻辑

详情请见
https://github.com/wamic67/selective-learning-tsf 的sl_MCdopout.py

跑得结果后, 手动归档, 然后用
```bash
tensorboard --logdir .
```
