# This is a modified version based on basicts.runners.callback.selective_learning
# Implements Dual-Branch Contrastive Learning for Uncertainty Estimation

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from basicts.runners.callback import BasicTSCallback
from basicts.utils import RunnerStatus
from easytorch.core.checkpoint import load_ckpt
from easytorch.device import to_device
from easytorch.utils import get_local_rank
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

if TYPE_CHECKING:
    from basicts.runners.basicts_runner import BasicTSRunner


class UncertaintyBranch(nn.Module):
    """
    不确定性预测分支（轻量MLP）。

    输入：模型的隐藏表示或原始输入
    输出：每个timestep的不确定性分数 u_t ∈ [0, 1]
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, output_len: int = 96, num_features: int = 7):
        """
        Args:
            input_dim: 输入特征维度（通常是input_len * num_features或hidden_dim）
            hidden_dim: 隐藏层维度
            output_len: 预测长度
            num_features: 特征/通道数
        """
        super().__init__()
        self.output_len = output_len
        self.num_features = num_features

        # 2层MLP + Sigmoid输出
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_len * num_features),
            nn.Sigmoid()  # 输出范围 [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入张量，shape (batch_size, input_len, num_features)

        Returns:
            uncertainty: 不确定性分数，shape (batch_size, output_len, num_features)
        """
        batch_size = x.shape[0]
        # 展平输入
        x_flat = x.view(batch_size, -1)
        # MLP前向传播
        out = self.mlp(x_flat)
        # 重塑为 (batch_size, output_len, num_features)
        uncertainty = out.view(batch_size, self.output_len, self.num_features)
        return uncertainty


class SelectiveLearning(BasicTSCallback):
    """
    双分支对比学习的选择性学习回调。

    核心思路：
    1. 在原预测模型旁新增一个不确定性预测分支（MLP）
    2. 通过对比学习训练该分支：
       - 正样本（低不确定性）：MSE误差小于均值的timestep，目标 u_t → 0
       - 负样本（高不确定性）：MSE误差大于均值k倍的timestep，目标 u_t → 1
    3. 推理/训练时使用分支输出的 u_t 进行筛选

    Args:
        r_u (float, optional): 不确定性掩码比例（备用），范围 (0, 1)。Default: None.
        r_a (float, optional): 异常掩码比例，范围 (0, 1)。Default: None.
        estimator (nn.Module, optional): 异常掩码的估计模型。Default: None.
        ckpt_path (str, optional): 估计模型的检查点路径。Default: None.
        uncertainty_threshold (float): 不确定性阈值 γ_u，u_t > γ_u 视为高不确定性。Default: 0.5.
        contrastive_alpha (float): 对比损失权重 α。Default: 0.1.
        high_uncertainty_multiplier (float): 高不确定性判定倍数（误差 > k * mean）。Default: 2.0.
        hidden_dim (int): 不确定性分支隐藏层维度。Default: 128.
        warmup_epochs (int): 预热轮数，前几轮不应用mask让分支学习。Default: 1.
    """

    def __init__(
            self,
            r_u: Optional[float] = None,
            r_a: Optional[float] = None,
            estimator: Optional[nn.Module] = None,
            ckpt_path: Optional[str] = None,
            uncertainty_threshold: float = 0.5,
            contrastive_alpha: float = 0.1,
            high_uncertainty_multiplier: float = 2.0,
            hidden_dim: int = 128,
            warmup_epochs: int = 1):

        super().__init__()
        self.r_u = r_u
        self.r_a = r_a
        self.estimator = estimator
        self.ckpt_path = ckpt_path

        # 双分支相关参数
        self.uncertainty_threshold = uncertainty_threshold
        self.contrastive_alpha = contrastive_alpha
        self.high_uncertainty_multiplier = high_uncertainty_multiplier
        self.hidden_dim = hidden_dim
        self.warmup_epochs = warmup_epochs

        if self.r_a is not None and self.estimator is None:
            raise RuntimeError("Anomaly mask ratio is set but estimation model is not provided.")
        if self.estimator is not None and self.ckpt_path is None:
            raise RuntimeError("Estimation model is set but checkpoint path is not provided.")

        # 不确定性分支（在on_train_start中初始化）
        self.uncertainty_branch: UncertaintyBranch = None
        self.uncertainty_optimizer: torch.optim.Optimizer = None

        # 历史数据存储（用于统计）
        self.history_residual: torch.Tensor = None
        self.num_samples: int = None
        self.uncertainty_mask: torch.Tensor = None

        # 运行时统计
        self.running_mean_error: torch.Tensor = None
        self.running_count: int = 0
        self.current_epoch: int = 0

    def on_train_start(self, runner: "BasicTSRunner"):
        runner.logger.info(
            f"Use selective learning (Dual-Branch) with threshold={self.uncertainty_threshold}, "
            f"alpha={self.contrastive_alpha}, high_mult={self.high_uncertainty_multiplier}, "
            f"warmup={self.warmup_epochs} epochs."-
        )
        self._load_estimator(runner)
        self.num_samples = len(runner.train_data_loader.dataset)
        runner.train_data_loader = _DataLoaderWithIndex(runner.train_data_loader)

        # 延迟初始化不确定性分支（需要知道维度）
        self._branch_initialized = False

    def _initialize_uncertainty_branch(self, runner: "BasicTSRunner", input_shape: tuple, output_shape: tuple):
        """
        初始化不确定性预测分支。

        Args:
            runner: BasicTSRunner实例
            input_shape: 输入形状 (batch, input_len, num_features)
            output_shape: 输出形状 (batch, output_len, num_features)
        """
        _, input_len, input_features = input_shape
        _, output_len, num_features = output_shape

        input_dim = input_len * input_features

        self.uncertainty_branch = UncertaintyBranch(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            output_len=output_len,
            num_features=num_features
        )

        # 移动到正确的设备
        device = next(runner.model.parameters()).device
        self.uncertainty_branch = self.uncertainty_branch.to(device)

        # 创建优化器
        self.uncertainty_optimizer = torch.optim.Adam(
            self.uncertainty_branch.parameters(),
            lr=1e-3,
            weight_decay=1e-5
        )

        # DDP支持
        if torch.distributed.is_initialized():
            self.uncertainty_branch = DDP(
                self.uncertainty_branch,
                device_ids=[get_local_rank()],
                find_unused_parameters=True
            )

        runner.logger.info(
            f"Initialized uncertainty branch: input_dim={input_dim}, "
            f"hidden_dim={self.hidden_dim}, output=({output_len}, {num_features})"
        )

        self._branch_initialized = True

    def _compute_contrastive_loss(self, uncertainty_scores: torch.Tensor,
                                  residual: torch.Tensor) -> torch.Tensor:
        """
        计算对比学习损失。

        基于当前batch的预测误差生成软标签：
        - 低误差 (< mean) → 目标 0（低不确定性）
        - 高误差 (> k * mean) → 目标 1（高不确定性）
        - 中间误差 → 使用软标签插值

        Args:
            uncertainty_scores: 不确定性分支输出，shape (batch, output_len, num_features)
            residual: 预测残差（绝对值），shape (batch, output_len, num_features)

        Returns:
            contrastive_loss: 对比损失（标量）
        """
        # 计算每个timestep的误差均值（跨batch维度）
        # 使用running mean来稳定训练
        batch_mean = residual.mean(dim=0, keepdim=True)  # (1, H, C)

        # 更新running mean（指数移动平均）
        if self.running_mean_error is None:
            self.running_mean_error = batch_mean.detach()
        else:
            momentum = 0.9
            self.running_mean_error = momentum * self.running_mean_error + (1 - momentum) * batch_mean.detach()

        mean_error = self.running_mean_error

        # 生成软标签
        # 低不确定性：误差 < mean → label closer to 0
        # 高不确定性：误差 > k * mean → label closer to 1
        low_threshold = mean_error
        high_threshold = mean_error * self.high_uncertainty_multiplier

        # 软标签：线性插值
        # y = 0 when residual <= low_threshold
        # y = 1 when residual >= high_threshold
        # y = (residual - low) / (high - low) otherwise
        soft_labels = (residual - low_threshold) / (high_threshold - low_threshold + 1e-8)
        soft_labels = soft_labels.clamp(0, 1)

        # 二元交叉熵损失
        # BCE(u, y) = -y*log(u) - (1-y)*log(1-u)
        contrastive_loss = F.binary_cross_entropy(uncertainty_scores, soft_labels.detach())

        return contrastive_loss

    def _compute_contrastive_loss_hard(self, uncertainty_scores: torch.Tensor,
                                       residual: torch.Tensor) -> torch.Tensor:
        """
        计算对比学习损失（硬标签版本）。

        Args:
            uncertainty_scores: 不确定性分支输出
            residual: 预测残差

        Returns:
            contrastive_loss: 对比损失
        """
        # 使用running mean
        if self.running_mean_error is None:
            mean_error = residual.mean()
        else:
            mean_error = self.running_mean_error.mean()

        # 硬标签
        low_mask = residual < mean_error  # 低不确定性
        high_mask = residual > (mean_error * self.high_uncertainty_multiplier)  # 高不确定性

        # 只对有明确标签的样本计算损失
        loss = 0.0
        count = 0

        if low_mask.any():
            low_loss = F.binary_cross_entropy(
                uncertainty_scores[low_mask],
                torch.zeros_like(uncertainty_scores[low_mask])
            )
            loss = loss + low_loss
            count += 1

        if high_mask.any():
            high_loss = F.binary_cross_entropy(
                uncertainty_scores[high_mask],
                torch.ones_like(uncertainty_scores[high_mask])
            )
            loss = loss + high_loss
            count += 1

        if count > 0:
            loss = loss / count

        return loss

    def on_compute_loss(self, runner: "BasicTSRunner", **kwargs):
        if runner.status == RunnerStatus.TRAINING:
            forward_return = kwargs["forward_return"]
            data = kwargs["data"]
            residual = torch.abs(forward_return["prediction"] - forward_return["targets"])

            # 获取输入数据
            input_data = data.get("inputs", data.get("history"))
            if input_data is not None and input_data.dim() == 4:
                # [batch, time, nodes, features] -> [batch, time, nodes]
                input_data = input_data[:, :, :, 0]

            # 延迟初始化不确定性分支
            if not self._branch_initialized and input_data is not None:
                self._initialize_uncertainty_branch(
                    runner,
                    input_shape=input_data.shape,
                    output_shape=forward_return["targets"].shape
                )

            # === 双分支对比学习 ===
            if self._branch_initialized and input_data is not None:
                # 1. 前向传播：获取不确定性分数
                uncertainty_scores = self.uncertainty_branch(input_data)
                # uncertainty_scores: (batch, output_len, num_features), 值域 [0, 1]

                # 2. 计算对比损失
                contrastive_loss = self._compute_contrastive_loss(uncertainty_scores, residual)

                # 3. 更新不确定性分支（单独优化器）
                self.uncertainty_optimizer.zero_grad()
                contrastive_loss.backward(retain_graph=True)
                self.uncertainty_optimizer.step()

                # 4. 将对比损失加入总损失（可选，用于监控）
                # 这里我们把它作为额外信息存储，不直接加到主损失
                forward_return["contrastive_loss"] = contrastive_loss.detach()

                # 5. 应用不确定性掩码（预热期后）
                if self.current_epoch >= self.warmup_epochs:
                    # 使用阈值生成mask
                    # u_t > threshold → 高不确定性 → mask掉（0）
                    # u_t <= threshold → 低不确定性 → 保留（1）
                    with torch.no_grad():
                        unc_mask = (uncertainty_scores <= self.uncertainty_threshold).float()

                    forward_return["targets_mask"] = forward_return["targets_mask"] * unc_mask
                    forward_return["uncertainty_scores"] = uncertainty_scores.detach()

                    # 记录mask比例
                    mask_ratio = unc_mask.mean().item()
                    forward_return["uncertainty_mask_ratio"] = mask_ratio

            # === 原有的不确定性掩码逻辑（基于历史残差熵）===
            if self.r_u is not None:
                batch_size, output_len, num_features = forward_return["targets"].shape

                if self.history_residual is None:
                    self.history_residual = torch.empty(
                        (self.num_samples, output_len, num_features), device="cpu")

                # 更新历史残差
                idx: torch.Tensor = data["idx"].to("cpu")
                self.history_residual[idx] = residual.detach().cpu()

                # 应用Mask（如果已有上一轮计算的mask）
                if self.uncertainty_mask is not None:
                    seq_len = residual.shape[1]
                    time_indices = torch.arange(seq_len, device=idx.device)
                    expanded_idx = idx.unsqueeze(-1) + time_indices
                    max_idx = self.uncertainty_mask.shape[0] - 1
                    expanded_idx = expanded_idx.clamp(max=max_idx)
                    unc_mask = self.uncertainty_mask[expanded_idx].to(residual.device)
                    forward_return["targets_mask"] = forward_return["targets_mask"] * unc_mask

            # === 异常掩码 ===
            if self.r_a is not None:
                est_fr = runner._forward(self.estimator, data, step=0)
                residual_lb = torch.abs(est_fr["prediction"] - forward_return["targets"])
                dist = residual - residual_lb
                thresholds = torch.quantile(dist, self.r_a, dim=1, keepdim=True)
                ano_mask = dist > thresholds
                forward_return["targets_mask"] = forward_return["targets_mask"] * ano_mask

    def on_epoch_end(self, runner, **kwargs):
        self.current_epoch += 1

        # 原有的基于熵的不确定性计算
        if self.r_u is not None and self.history_residual is not None:
            res_entropy = self._compute_entropy(self.history_residual)
            thresholds = torch.quantile(res_entropy, 1 - self.r_u, dim=0, keepdim=True)
            self.uncertainty_mask = res_entropy < thresholds

        # 记录不确定性分支的统计信息
        if self._branch_initialized and self.running_mean_error is not None:
            mean_err = self.running_mean_error.mean().item()
            runner.logger.info(
                f"Epoch {self.current_epoch}: running_mean_error={mean_err:.6f}, "
                f"threshold={self.uncertainty_threshold}"
            )

    def _load_estimator(self, runner: "BasicTSRunner"):
        if self.estimator is None:
            return

        runner.logger.info(f"Building estimation model {self.estimator.__class__.__name__}.")
        self.estimator = to_device(self.estimator)

        if torch.distributed.is_initialized():
            self.estimator = DDP(
                self.estimator,
                device_ids=[get_local_rank()],
                find_unused_parameters=runner.cfg.ddp_find_unused_parameters
            )

        try:
            checkpoint_dict = load_ckpt(None, ckpt_path=self.ckpt_path, logger=runner.logger)
            if isinstance(self.estimator, DDP):
                self.estimator.module.load_state_dict(checkpoint_dict["model_state_dict"])
            else:
                self.estimator.load_state_dict(checkpoint_dict["model_state_dict"])
        except (IndexError, OSError) as e:
            raise OSError(f"Ckpt file {self.ckpt_path} does not exist") from e

    def _compute_entropy(self, residual: torch.Tensor):
        """计算残差熵（原有方法）"""
        num_samples, output_len, num_features = residual.shape

        ids = (torch.arange(num_samples, device=residual.device)[:, None] + \
               torch.arange(output_len, device=residual.device)[None, :])

        x_flat = residual.view(-1, num_features)
        ids_flat = ids.view(-1, 1).expand(-1, num_features)

        result_shape = (num_samples + output_len - 1, num_features)
        sum_per_id = torch.zeros(result_shape, dtype=residual.dtype, device=residual.device)
        sum_squared_per_id = torch.zeros_like(sum_per_id)

        sum_per_id.scatter_add_(0, ids_flat, x_flat)
        sum_squared_per_id.scatter_add_(0, ids_flat, (residual ** 2).view(-1, num_features))

        counts = torch.bincount(ids.view(-1), minlength=num_samples + output_len - 1).to(dtype=residual.dtype)
        counts = counts.unsqueeze(-1).expand(-1, num_features)

        mean = sum_per_id / counts
        var = (sum_squared_per_id / counts) - mean.pow(2)

        return var


class _DataLoaderWithIndex:
    """DataLoader包装器，添加样本索引"""

    def __init__(self, dataloader: DataLoader):
        self._dataloader = dataloader
        self.dataset = dataloader.dataset
        self.collate_fn = dataloader.collate_fn or default_collate
        self.batch_sampler = dataloader.batch_sampler

    def __iter__(self):
        for batch_indices in self.batch_sampler:
            batch = [self.dataset[i] for i in batch_indices]
            collated = self.collate_fn(batch)

            idx_tensor = torch.tensor(batch_indices, dtype=torch.long)
            if isinstance(collated, dict):
                collated = dict(collated)
                collated["idx"] = idx_tensor
                yield collated
            else:
                yield collated, idx_tensor

    def __len__(self):
        return len(self._dataloader)

    def __getattr__(self, name):
        return getattr(self._dataloader, name)
