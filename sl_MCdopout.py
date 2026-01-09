# 这是基于 basicts.runners.callback.selective_learning 的修改版本
# 修改内容：将基于历史残差的不确定性计算替换为 MC-Dropout（蒙特卡洛 Dropout）不确定性计算。

from typing import TYPE_CHECKING, Optional

import torch
from basicts.runners.callback import BasicTSCallback
from basicts.utils import RunnerStatus
from easytorch.core.checkpoint import load_ckpt
from easytorch.device import to_device
from easytorch.utils import get_local_rank
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

if TYPE_CHECKING:
    from basicts.runners.basicts_runner import BasicTSRunner


class SelectiveLearning(BasicTSCallback):
    """
    选择性学习回调函数 (MC-Dropout 版本)。

    核心功能：
    1. 不确定性估计 (Uncertainty)：使用 MC-Dropout（计算多次前向传播的预测方差）。
    2. 异常检测 (Anomaly)：使用一个外部的估计器模型 (Estimator) 进行辅助判断。

    参数Args:
        r_u (float, optional): 不确定性掩码比例，范围 (0, 1)。
                               例如 0.2 表示过滤掉不确定性最高的 20% 数据。默认: None。
        r_a (float, optional): 异常掩码比例，范围 (0, 1)。
                               例如 0.1 表示过滤掉最异常的 10% 数据。默认: None。
        estimator (nn.Module, optional): 用于异常掩码计算的估计器模型。默认: None。
        ckpt_path (str, optional): 估计器模型的权重文件路径。默认: None。
        mc_iters (int, optional): 用于不确定性估计的蒙特卡洛采样次数 (即前向传播次数)。
                                  次数越多越准但越慢。默认: 10。
    """

    def __init__(
            self,
            r_u: Optional[float] = None,
            r_a: Optional[float] = None,
            estimator: Optional[nn.Module] = None,
            ckpt_path: Optional[str] = None,
            mc_iters: int = 10):

        super().__init__()
        self.r_u = r_u
        self.r_a = r_a
        self.estimator = estimator
        self.ckpt_path = ckpt_path
        self.mc_iters = mc_iters

        # 检查参数合法性
        if self.r_a is not None and self.estimator is None:
            raise RuntimeError("设置了异常掩码比例 (r_a)，但未提供估计器模型 (estimator)。")
        if self.estimator is not None and self.ckpt_path is None:
            raise RuntimeError("设置了估计器模型，但未提供权重文件路径 (ckpt_path)。")

    # def on_train_start(self, runner: "BasicTSRunner"):
    #     """
    #     训练开始时的初始化操作。
    #     """
    #     runner.logger.info(f"启用选择性学习 (MC-Dropout): r_u={self.r_u}, mc_iters={self.mc_iters}, r_a={self.r_a}.")
    #
    #     # 仅当启用了异常掩码 (r_a) 时，才加载估计器模型
    #     if self.r_a is not None:
    #         self._load_estimator(runner)
    #
    #     # 注意：我们移除了原有的 _DataLoaderWithIndex
    #     # 因为 MC-Dropout 是实时计算方差，不需要依赖数据的全局索引 (Index) 去查历史记录。
    def on_train_start(self, runner: "BasicTSRunner"):
        """
        训练开始时的初始化操作 + 安全检查
        """
        runner.logger.info(f"启用选择性学习 (MC-Dropout): r_u={self.r_u}, mc_iters={self.mc_iters}, r_a={self.r_a}.")

        # 1. 检查模型是否具备 MC-Dropout 的条件
        if self.r_u is not None:
            self._check_dropout_validity(runner)

        # 2. 加载异常检测模型
        if self.r_a is not None:
            self._load_estimator(runner)

    def _check_dropout_validity(self, runner: "BasicTSRunner"):
        """
        [新增方法] 检查模型中是否存在有效的 Dropout 层。
        """
        has_dropout = False
        dropout_modules = []

        # 遍历模型的所有子模块
        # runner.model 可能是 DDP 包装过的，也可能是原始 model
        model_to_check = runner.model.module if hasattr(runner.model, "module") else runner.model

        for name, module in model_to_check.named_modules():
            # 检查是否是 Dropout 层，并且丢弃概率 p > 0
            if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
                if module.p > 0:
                    has_dropout = True
                    dropout_modules.append(f"{name} (p={module.p})")

        if has_dropout:
            runner.logger.info(
                f"检测到有效的 Dropout 层，MC-Dropout 已就绪。发现层: {dropout_modules[:3]}...")  # 只打印前3个避免刷屏
        else:
            runner.logger.warning(
                "【严重警告】未在模型中检测到 p>0 的 nn.Dropout 层！\n"
                "    -> MC-Dropout 将无法产生方差，所有样本的不确定性将为 0。\n"
                "    -> 建议：\n"
                "       1. 检查模型配置 (Config)，确保 'dropout': 0.1 或更高。\n"
                "       2. 如果模型本身不支持 Dropout，请考虑使用 '输入扰动' 策略代替。"
            )
            # 你甚至可以在这里 raise ValueError 强制停止训练，取决于你的严格程度

    def on_compute_loss(self, runner: "BasicTSRunner", **kwargs):
        """
        在计算 Loss 之前执行，用于生成掩码 (Mask) 来过滤难样本或异常样本。
        """
        if runner.status == RunnerStatus.TRAINING:
            forward_return = kwargs["forward_return"]
            data = kwargs["data"]
            # 计算当前模型的标准预测残差 (绝对误差)，后续异常检测会用到
            residual = torch.abs(forward_return["prediction"] - forward_return["targets"])

            # ==========================================
            # 1. 不确定性掩码 (Uncertainty Mask) - MC-Dropout 修改版
            # ==========================================
            if self.r_u is not None:
                # 保存原始的训练模式状态 (通常本来就是 True)
                original_mode = runner.model.training

                # 强制模型进入训练模式，确保 Dropout 层是开启的 (Active)
                # 这是 MC-Dropout 生效的关键
                runner.model.train()

                mc_predictions = []
                # 使用 no_grad，因为这 mc_iters 次预测只是为了算方差，不需要反向传播，节省显存
                with torch.no_grad():
                    for _ in range(self.mc_iters):
                        # =============================================
                        # 关键修复：使用 runner._forward() 而不是直接调用 model(data)
                        # runner._forward() 会正确地从 data 字典中提取输入张量，
                        # 并以正确的方式调用模型
                        # =============================================
                        output = runner._forward(runner.model, data, step=0)

                        # 提取预测结果
                        if isinstance(output, dict):
                            pred = output["prediction"]
                        else:
                            pred = output
                        mc_predictions.append(pred)

                # 恢复原始模式
                runner.model.train(original_mode)

                # 计算方差 (Variance)
                # 堆叠后的形状: [K, Batch, Seq_Len, Features] (K = mc_iters)
                mc_predictions = torch.stack(mc_predictions)
                # 沿第0维计算方差，形状变为: [Batch, Seq_Len, Features]
                variance = torch.var(mc_predictions, dim=0)

                # 计算阈值并生成掩码
                if variance.numel() > 0:
                    # 计算当前 Batch 内的方差分位数阈值
                    # 我们希望保留方差小的 (确定的)，过滤方差大的 (不确定的)
                    threshold = torch.quantile(variance.float(), 1 - self.r_u)

                    # 生成掩码: 方差 < 阈值 为 True (1，保留)，否则为 False (0，过滤)
                    unc_mask = variance < threshold
                    unc_mask = unc_mask.to(residual.device)

                    # 将生成的 unc_mask 应用到 forward_return["targets_mask"] 中
                    if "targets_mask" in forward_return:
                        forward_return["targets_mask"] = forward_return["targets_mask"] * unc_mask
                    else:
                        forward_return["targets_mask"] = unc_mask

            # ==========================================
            # 2. 异常掩码 (Anomaly Mask) - 保留原有逻辑
            # ==========================================
            if self.r_a is not None:
                # 使用外部加载的 estimator 模型进行一次预测
                est_fr = runner._forward(self.estimator, data, step=0)
                # 计算 estimator 的预测误差
                residual_lb = torch.abs(est_fr["prediction"] - forward_return["targets"])

                # 计算距离：当前模型误差 - estimator误差
                # 逻辑是：如果当前模型错得很离谱，而 estimator 却预测得很准，说明数据本身可能没问题，是当前模型没学好。
                # 但如果 estimator 也预测不准，可能说明数据本身就是异常的。
                dist = residual - residual_lb

                # 计算阈值，过滤掉 dist 过大的部分
                thresholds = torch.quantile(
                    dist, self.r_a, dim=1, keepdim=True)
                ano_mask = dist > thresholds

                # 应用异常掩码
                if "targets_mask" in forward_return:
                    forward_return["targets_mask"] = forward_return["targets_mask"] * ano_mask
                else:
                    forward_return["targets_mask"] = ano_mask

    def _load_estimator(self, runner: "BasicTSRunner"):
        """
        加载用于异常检测的预训练 Estimator 模型。
        """
        runner.logger.info(f"正在构建估计模型 (estimator): {self.estimator.__class__.__name__}.")
        self.estimator = to_device(self.estimator)

        # DDP (分布式数据并行) 处理
        if torch.distributed.is_initialized():
            self.estimator = DDP(
                self.estimator,
                device_ids=[get_local_rank()],
                find_unused_parameters=runner.cfg.ddp_find_unused_parameters
            )

        # 加载模型权重
        try:
            checkpoint_dict = load_ckpt(None, ckpt_path=self.ckpt_path, logger=runner.logger)
            if isinstance(self.estimator, DDP):
                self.estimator.module.load_state_dict(checkpoint_dict["model_state_dict"])
            else:
                self.estimator.load_state_dict(checkpoint_dict["model_state_dict"])
        except (IndexError, OSError) as e:
            raise OSError(f"权重文件 (Ckpt file) 不存在: {self.ckpt_path}") from e
