# This is a modified version based on gradient norm uncertainty
# Original: basicts.runners.callback.selective_learning

from typing import TYPE_CHECKING, Optional

import torch
from basicts.runners.callback import BasicTSCallback
from basicts.utils import RunnerStatus
from easytorch.core.checkpoint import load_ckpt
from easytorch.device import to_device
from easytorch.utils import get_local_rank
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

if TYPE_CHECKING:
    from basicts.runners.basicts_runner import BasicTSRunner


class SelectiveLearning(BasicTSCallback):
    """
    Selective learning callback based on gradient norm uncertainty.

    核心思路：不确定性高的 timestep，模型对输入的微小扰动更敏感，
    表现为预测值关于输入的梯度范数更大。

    Args:
        r_u (float, optional): Uncertainty mask ratio, a float in (0, 1). Default: None.
        r_a (float, optional): Anomaly mask ratio, a float in (0, 1). Default: None.
        estimator (nn.Module, optional): Estimation model for anomaly mask. Default: None.
        ckpt_path (str, optional): Path to the checkpoint of the estimation model. Default: None.
        gradient_accumulate_steps (int): 累积多少个 batch 后更新 uncertainty mask. Default: 100.
        use_checkpoint (bool): 是否使用梯度 checkpoint 优化内存. Default: False.
    """

    def __init__(
            self,
            r_u: Optional[float] = None,
            r_a: Optional[float] = None,
            estimator: Optional[nn.Module] = None,
            ckpt_path: Optional[str] = None,
            gradient_accumulate_steps: int = 100,
            use_checkpoint: bool = False):

        super().__init__()
        self.r_u = r_u
        self.r_a = r_a
        self.estimator = estimator
        self.ckpt_path = ckpt_path
        self.gradient_accumulate_steps = gradient_accumulate_steps
        self.use_checkpoint = use_checkpoint

        if self.r_a is not None and self.estimator is None:
            raise RuntimeError("Anomaly mask ratio is set but estimation model is not provided.")
        if self.estimator is not None and self.ckpt_path is None:
            raise RuntimeError("Estimation model is set but checkpoint path is not provided.")

        # 存储梯度范数历史
        self.history_grad_norm: torch.Tensor = None
        self.num_samples: int = None
        self.uncertainty_mask: torch.Tensor = None
        self.step_counter: int = 0

    def on_train_start(self, runner: "BasicTSRunner"):
        runner.logger.info(
            f"Use selective learning (Gradient Norm) with r_u={self.r_u}, r_a={self.r_a}, "
            f"accumulate_steps={self.gradient_accumulate_steps}."
        )
        self._load_estimator(runner)
        self.num_samples = len(runner.train_data_loader.dataset)
        runner.train_data_loader = _DataLoaderWithIndex(runner.train_data_loader)

    def _compute_gradient_norm_uncertainty(
            self,
            runner: "BasicTSRunner",
            data: dict,
            forward_return: dict
    ) -> torch.Tensor:
        """
        计算预测值关于输入的梯度范数作为不确定性度量。

        Args:
            runner: BasicTSRunner 实例
            data: 输入数据字典，包含 'inputs' 等
            forward_return: 前向传播返回值，包含 'prediction'

        Returns:
            grad_norm: shape (batch_size, output_len, num_features)，每个预测点的梯度范数
        """
        # 获取输入张量 - 通常是 'inputs' 或 'history'
        input_key = 'inputs' if 'inputs' in data else 'history'
        inputs = data[input_key]  # shape: (B, L, C) - batch, input_len, features

        # 确保输入需要梯度
        inputs_for_grad = inputs.clone().detach().requires_grad_(True)

        # 创建新的 data dict，替换输入
        data_with_grad = dict(data)
        data_with_grad[input_key] = inputs_for_grad

        # 重新前向传播以建立计算图
        model = runner.model
        if isinstance(model, DDP):
            model = model.module

        # 临时设置为 eval 模式以获得确定性输出（可选）
        was_training = model.training

        with torch.enable_grad():
            # 前向传播
            forward_return_grad = runner._forward(model, data_with_grad, step=0)
            prediction = forward_return_grad["prediction"]  # (B, H, C)

            batch_size, output_len, num_features = prediction.shape
            input_len = inputs_for_grad.shape[1]

            # 计算每个输出时间步的梯度范数
            grad_norms = torch.zeros(
                batch_size, output_len, num_features,
                device=prediction.device
            )

            for t in range(output_len):
                for c in range(num_features):
                    # 对每个 (timestep, feature) 计算梯度
                    # 使用 sum 聚合 batch 维度
                    scalar_output = prediction[:, t, c].sum()

                    # 计算梯度
                    grad = torch.autograd.grad(
                        outputs=scalar_output,
                        inputs=inputs_for_grad,
                        retain_graph=True,
                        create_graph=False,
                        allow_unused=True
                    )[0]  # shape: (B, L, C)

                    if grad is not None:
                        # 使用 reshape 替代 view，处理非连续张量
                        grad_norm_per_sample = torch.norm(
                            grad.contiguous().reshape(batch_size, -1),
                            p=2,
                            dim=1
                        )  # (B,)
                        grad_norms[:, t, c] = grad_norm_per_sample

        # 恢复训练状态
        if was_training:
            model.train()

        return grad_norms

    def _compute_gradient_norm_efficient(
            self,
            runner: "BasicTSRunner",
            data: dict,
            forward_return: dict
    ) -> torch.Tensor:
        """
        高效版本：使用聚合输出一次性计算梯度范数。
        适用于不需要逐 timestep 精细控制的场景。

        Returns:
            grad_norm: shape (batch_size, output_len, num_features)
        """
        input_key = 'inputs' if 'inputs' in data else 'history'
        inputs = data[input_key]

        inputs_for_grad = inputs.clone().detach().requires_grad_(True)
        data_with_grad = dict(data)
        data_with_grad[input_key] = inputs_for_grad

        model = runner.model
        if isinstance(model, DDP):
            model = model.module

        with torch.enable_grad():
            forward_return_grad = runner._forward(model, data_with_grad, step=0)
            prediction = forward_return_grad["prediction"]  # (B, H, C)

            batch_size, output_len, num_features = prediction.shape

            # 使用 Jacobian 向量积的技巧
            # 对每个输出元素创建单位向量，通过 backward 获取梯度
            grad_norms = torch.zeros(
                batch_size, output_len, num_features,
                device=prediction.device
            )

            # 展平输出用于高效计算
            pred_flat = prediction.reshape(batch_size, -1)  # (B, H*C)

            for i in range(output_len * num_features):
                # 创建 one-hot 向量
                v = torch.zeros_like(pred_flat)
                v[:, i] = 1.0

                # 计算 Jacobian-vector product (反向模式)
                inputs_for_grad.grad = None
                pred_flat.backward(v, retain_graph=True)

                if inputs_for_grad.grad is not None:
                    # 使用 contiguous().reshape() 处理非连续张量
                    grad_norm = torch.norm(
                        inputs_for_grad.grad.contiguous().reshape(batch_size, -1),
                        p=2, dim=1
                    )
                    t_idx = i // num_features
                    c_idx = i % num_features
                    grad_norms[:, t_idx, c_idx] = grad_norm

        return grad_norms

    def _compute_gradient_norm_fast(
            self,
            runner: "BasicTSRunner",
            data: dict,
            forward_return: dict
    ) -> torch.Tensor:
        """
        最快版本：直接对整体预测计算梯度范数，不区分各个输出维度。
        返回一个粗略的不确定性估计。

        Returns:
            grad_norm: shape (batch_size, output_len, num_features) - 广播填充
        """
        input_key = 'inputs' if 'inputs' in data else 'history'
        inputs = data[input_key]

        inputs_for_grad = inputs.clone().detach().requires_grad_(True)
        data_with_grad = dict(data)
        data_with_grad[input_key] = inputs_for_grad

        model = runner.model
        if isinstance(model, DDP):
            model = model.module

        with torch.enable_grad():
            forward_return_grad = runner._forward(model, data_with_grad, step=0)
            prediction = forward_return_grad["prediction"]  # (B, H, C)

            batch_size, output_len, num_features = prediction.shape

            # 对整体预测求和，一次 backward
            total_loss = prediction.sum()

            grad = torch.autograd.grad(
                outputs=total_loss,
                inputs=inputs_for_grad,
                retain_graph=False,
                create_graph=False
            )[0]  # (B, L, C)

            # 使用 contiguous().reshape() 替代 view()
            # 梯度张量可能在内存中不连续，需要先调用 contiguous()
            grad_norm_total = torch.norm(
                grad.contiguous().reshape(batch_size, -1),
                p=2,
                dim=1
            )  # (B,)

            # 广播到所有 timestep 和 feature
            grad_norms = grad_norm_total.view(batch_size, 1, 1).expand(
                batch_size, output_len, num_features
            ).clone()

        return grad_norms

    def _compute_gradient_norm_per_timestep(
            self,
            runner: "BasicTSRunner",
            data: dict,
            forward_return: dict
    ) -> torch.Tensor:
        """
        中等精度版本：对每个输出 timestep 分别计算梯度范数。
        比 fast 版本更精细，比 uncertainty 版本更快。

        Returns:
            grad_norm: shape (batch_size, output_len, num_features)
        """
        input_key = 'inputs' if 'inputs' in data else 'history'
        inputs = data[input_key]

        inputs_for_grad = inputs.clone().detach().requires_grad_(True)
        data_with_grad = dict(data)
        data_with_grad[input_key] = inputs_for_grad

        model = runner.model
        if isinstance(model, DDP):
            model = model.module

        with torch.enable_grad():
            forward_return_grad = runner._forward(model, data_with_grad, step=0)
            prediction = forward_return_grad["prediction"]  # (B, H, C)

            batch_size, output_len, num_features = prediction.shape

            grad_norms = torch.zeros(
                batch_size, output_len, num_features,
                device=prediction.device
            )

            # 对每个 timestep 计算梯度范数
            for t in range(output_len):
                # 对该 timestep 的所有 feature 求和
                timestep_output = prediction[:, t, :].sum()

                grad = torch.autograd.grad(
                    outputs=timestep_output,
                    inputs=inputs_for_grad,
                    retain_graph=(t < output_len - 1),  # 最后一个不需要保留图
                    create_graph=False
                )[0]  # (B, L, C)

                # 计算梯度范数并广播到所有 feature
                grad_norm = torch.norm(
                    grad.contiguous().reshape(batch_size, -1),
                    p=2, dim=1
                )  # (B,)

                grad_norms[:, t, :] = grad_norm.unsqueeze(-1).expand(-1, num_features)

        return grad_norms

    def on_compute_loss(self, runner: "BasicTSRunner", **kwargs):
        if runner.status == RunnerStatus.TRAINING:
            forward_return = kwargs["forward_return"]
            data = kwargs["data"]

            # ============ Gradient Norm Uncertainty Mask ============
            if self.r_u is not None:
                batch_size, output_len, num_features = forward_return["prediction"].shape

                # 初始化历史梯度范数存储
                if self.history_grad_norm is None:
                    self.history_grad_norm = torch.empty(
                        (self.num_samples, output_len, num_features),
                        device="cpu"
                    )

                # 计算当前 batch 的梯度范数
                grad_norms = self._compute_gradient_norm_fast(
                    runner, data, forward_return
                )

                # 更新历史记录
                idx: torch.Tensor = data["idx"].to("cpu")
                self.history_grad_norm[idx] = grad_norms.detach().cpu()

                self.step_counter += 1

                # 应用 Mask（如果已有上一轮计算的 mask）
                if self.uncertainty_mask is not None:
                    # 【关键修复】根据当前实际的 output_len 获取 mask
                    actual_output_len = forward_return["prediction"].shape[1]

                    # 方法1: 如果 uncertainty_mask 的长度与当前 output_len 一致，直接使用
                    if self.uncertainty_mask.shape[1] == actual_output_len:
                        # 直接通过 idx 索引获取对应的 mask
                        unc_mask = self.uncertainty_mask[idx].to(
                            forward_return["prediction"].device
                        )  # shape: (batch_size, output_len, num_features)
                    else:
                        # 方法2: 如果长度不一致，需要截断或填充
                        # 这种情况不应该发生，但作为容错处理
                        runner.logger.warning(
                            f"Uncertainty mask length mismatch: "
                            f"mask has {self.uncertainty_mask.shape[1]}, "
                            f"but prediction has {actual_output_len}. "
                            f"Truncating/padding mask."
                        )

                        mask_len = self.uncertainty_mask.shape[1]
                        if actual_output_len <= mask_len:
                            # 截断
                            unc_mask = self.uncertainty_mask[idx, :actual_output_len, :].to(
                                forward_return["prediction"].device
                            )
                        else:
                            # 填充（用 True 表示保留）
                            unc_mask = torch.ones(
                                batch_size, actual_output_len, num_features,
                                dtype=torch.bool,
                                device=forward_return["prediction"].device
                            )
                            unc_mask[:, :mask_len, :] = self.uncertainty_mask[idx].to(
                                forward_return["prediction"].device
                            )

                    # 应用 mask
                    forward_return["targets_mask"] = forward_return["targets_mask"] * unc_mask

            # ============ Anomaly Mask ============
            if self.r_a is not None:
                residual = torch.abs(forward_return["prediction"] - forward_return["targets"])
                est_fr = runner._forward(self.estimator, data, step=0)
                residual_lb = torch.abs(est_fr["prediction"] - forward_return["targets"])
                dist = residual - residual_lb
                thresholds = torch.quantile(
                    dist, self.r_a, dim=1, keepdim=True
                )
                ano_mask = dist > thresholds
                forward_return["targets_mask"] = forward_return["targets_mask"] * ano_mask

    def on_epoch_end(self, runner, **kwargs):
        """
        基于梯度范数计算 uncertainty mask。
        梯度范数越大 -> 不确定性越高 -> 应该被 mask 掉。
        """
        if self.r_u is not None and self.history_grad_norm is not None:
            # 直接使用梯度范数作为不确定性度量
            # 梯度范数越大，不确定性越高
            grad_norm = self.history_grad_norm

            # 计算阈值：保留梯度范数小的点（即不确定性低的点）
            # r_u 表示要 mask 掉的比例，所以阈值取 (1-r_u) 分位数
            thresholds = torch.quantile(
                grad_norm, 1 - self.r_u, dim=0, keepdim=True
            )

            # 梯度范数小于阈值的保留（mask=True），大于的丢弃（mask=False）
            self.uncertainty_mask = grad_norm < thresholds

            runner.logger.info(
                f"Updated uncertainty mask based on gradient norm. "
                f"Mask ratio: {(~self.uncertainty_mask).float().mean():.4f}"
            )

    def _load_estimator(self, runner: "BasicTSRunner"):
        if self.estimator is None:
            return

        runner.logger.info(f"Building estimation model {self.estimator.__class__.__name__}.")
        self.estimator = to_device(self.estimator)

        # DDP
        if torch.distributed.is_initialized():
            self.estimator = DDP(
                self.estimator,
                device_ids=[get_local_rank()],
                find_unused_parameters=runner.cfg.ddp_find_unused_parameters
            )

        # load model weights
        try:
            checkpoint_dict = load_ckpt(None, ckpt_path=self.ckpt_path, logger=runner.logger)
            if isinstance(self.estimator, DDP):
                self.estimator.module.load_state_dict(checkpoint_dict["model_state_dict"])
            else:
                self.estimator.load_state_dict(checkpoint_dict["model_state_dict"])
        except (IndexError, OSError) as e:
            raise OSError(f"Ckpt file {self.ckpt_path} does not exist") from e


class _DataLoaderWithIndex:
    """
    Wrapper for an existing DataLoader. Iteration yields:
      - if original collate returned a dict: that dict with key 'idx' added
      - else: (original_collated_batch, idx_tensor)
    Replace existing dataloader by this wrapper in on_train_start:
      trainer.train_dataloader = DataLoaderWithIndex(trainer.train_dataloader)
    """

    def __init__(self, dataloader: DataLoader):
        self._dataloader = dataloader
        self.dataset = dataloader.dataset
        # use provided collate_fn or fallback to default_collate
        self.collate_fn = dataloader.collate_fn or default_collate
        # use the dataloader's batch_sampler (contains the indices order)
        self.batch_sampler = dataloader.batch_sampler

    def __iter__(self):
        # iterate over batch indices and rebuild batches in main process
        for batch_indices in self.batch_sampler:
            # build the raw sample list exactly like DataLoader would pass to collate_fn
            batch = [self.dataset[i] for i in batch_indices]
            collated = self.collate_fn(batch)  # could be tensor, tuple, list, dict, etc.

            idx_tensor = torch.tensor(batch_indices, dtype=torch.long)  # CPU long by default
            # If collated is a dict, insert 'idx' key for convenience
            if isinstance(collated, dict):
                collated = dict(collated)  # make a shallow copy to be safe
                collated["idx"] = idx_tensor
                yield collated
            else:
                # otherwise keep original structure and append idx as second element
                yield collated, idx_tensor

    def __len__(self):
        # behave like original dataloader
        return len(self._dataloader)

    def __getattr__(self, name):
        # delegate other attributes/methods to underlying dataloader
        return getattr(self._dataloader, name)
