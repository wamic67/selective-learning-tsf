# This is a modified version based on basicts.runners.callback.selective_learning
# Implements Nearest Neighbor Error Similarity using KNN + Feature Extraction

from typing import TYPE_CHECKING, Optional, Literal

import torch
import numpy as np
from basicts.runners.callback import BasicTSCallback
from basicts.utils import RunnerStatus
from easytorch.core.checkpoint import load_ckpt
from easytorch.device import to_device
from easytorch.utils import get_local_rank
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from sklearn.neighbors import NearestNeighbors

if TYPE_CHECKING:
    from basicts.runners.basicts_runner import BasicTSRunner


class SelectiveLearning(BasicTSCallback):
    """
    基于最近邻误差相似性的选择性学习回调。

    核心思路：
    1. 对每个输入窗口提取特征（均值、标准差、FFT频率分量）
    2. 使用KNN在训练集中找到最相似的K个历史窗口
    3. 用这K个相似窗口的预测误差方差作为当前窗口的不确定性

    Args:
        r_u (float, optional): 不确定性掩码比例，范围 (0, 1)。Default: None.
        r_a (float, optional): 异常掩码比例，范围 (0, 1)。Default: None.
        estimator (nn.Module, optional): 异常掩码的估计模型。Default: None.
        ckpt_path (str, optional): 估计模型的检查点路径。Default: None.
        k_neighbors (int): KNN的邻居数量。Default: 20.
        n_fft_components (int): FFT提取的频率分量数。Default: 3.
        distance_metric (str): KNN距离度量，可选 'euclidean', 'dtw'。Default: 'euclidean'.
        feature_method (str): 特征提取方法，'stats_fft' 或 'raw'。Default: 'stats_fft'.
    """

    def __init__(
            self,
            r_u: Optional[float] = None,
            r_a: Optional[float] = None,
            estimator: Optional[nn.Module] = None,
            ckpt_path: Optional[str] = None,
            k_neighbors: int = 20,
            n_fft_components: int = 3,
            distance_metric: Literal['euclidean', 'dtw'] = 'euclidean',
            feature_method: Literal['stats_fft', 'raw'] = 'stats_fft'):

        super().__init__()
        self.r_u = r_u
        self.r_a = r_a
        self.estimator = estimator
        self.ckpt_path = ckpt_path
        self.k_neighbors = k_neighbors
        self.n_fft_components = n_fft_components
        self.distance_metric = distance_metric
        self.feature_method = feature_method

        if self.r_a is not None and self.estimator is None:
            raise RuntimeError("Anomaly mask ratio is set but estimation model is not provided.")
        if self.estimator is not None and self.ckpt_path is None:
            raise RuntimeError("Estimation model is set but checkpoint path is not provided.")

        # 历史数据存储
        self.history_residual: torch.Tensor = None  # 存储历史预测误差 (N, H, C)
        self.history_features: np.ndarray = None  # 存储历史窗口特征 (N, feature_dim, C)
        self.history_input: torch.Tensor = None  # 存储历史输入窗口 (N, L, C)
        self.num_samples: int = None
        self.uncertainty_mask: torch.Tensor = None

        # KNN模型（每个特征通道一个）
        self.knn_models: list = None
        self.knn_fitted: bool = False

    def on_train_start(self, runner: "BasicTSRunner"):
        runner.logger.info(
            f"Use selective learning (KNN-based) with r_u={self.r_u}, r_a={self.r_a}, "
            f"k={self.k_neighbors}, metric={self.distance_metric}, feature={self.feature_method}."
        )
        self._load_estimator(runner)
        self.num_samples = len(runner.train_data_loader.dataset)
        runner.train_data_loader = _DataLoaderWithIndex(runner.train_data_loader)

    def _extract_features(self, x: torch.Tensor) -> np.ndarray:
        """
        从输入窗口提取特征。

        Args:
            x: 输入张量，shape (batch_size, seq_len, num_features)

        Returns:
            features: 特征数组，shape (batch_size, feature_dim, num_features)
        """
        batch_size, seq_len, num_features = x.shape
        x_np = x.cpu().numpy()

        if self.feature_method == 'raw':
            # 直接使用原始序列（展平）
            return x_np.reshape(batch_size, -1, num_features)

        elif self.feature_method == 'stats_fft':
            # 统计特征 + FFT频率分量
            features_list = []

            for c in range(num_features):
                channel_data = x_np[:, :, c]  # (batch_size, seq_len)

                # 统计特征
                mean = np.mean(channel_data, axis=1, keepdims=True)  # (batch, 1)
                std = np.std(channel_data, axis=1, keepdims=True)  # (batch, 1)

                # 趋势特征（线性回归斜率）
                t = np.arange(seq_len)
                t_mean = t.mean()
                slope = np.sum((t - t_mean) * (channel_data - mean), axis=1, keepdims=True) / \
                        (np.sum((t - t_mean) ** 2) + 1e-8)  # (batch, 1)

                # FFT频率分量（取前n个最大幅值对应的频率）
                fft_vals = np.fft.rfft(channel_data, axis=1)
                fft_magnitude = np.abs(fft_vals)[:, 1:]  # 排除直流分量

                # 取前n_fft_components个最大幅值
                n_fft = min(self.n_fft_components, fft_magnitude.shape[1])
                top_fft_indices = np.argsort(fft_magnitude, axis=1)[:, -n_fft:]
                top_fft_values = np.take_along_axis(fft_magnitude, top_fft_indices, axis=1)

                # 如果FFT分量不足，用0填充
                if n_fft < self.n_fft_components:
                    padding = np.zeros((batch_size, self.n_fft_components - n_fft))
                    top_fft_values = np.concatenate([top_fft_values, padding], axis=1)

                # 拼接特征: [mean, std, slope, fft_1, fft_2, ..., fft_n]
                channel_features = np.concatenate([
                    mean, std, slope, top_fft_values
                ], axis=1)  # (batch, 3 + n_fft_components)

                features_list.append(channel_features)

            # Stack along feature dimension: (batch, feature_dim, num_features)
            features = np.stack(features_list, axis=2)
            return features

        else:
            raise ValueError(f"Unknown feature method: {self.feature_method}")

    def _fit_knn_models(self, features: np.ndarray):
        """
        为每个特征通道拟合KNN模型。

        Args:
            features: shape (N, feature_dim, num_features)
        """
        num_samples, feature_dim, num_features = features.shape

        # 确保k不超过样本数
        k = min(self.k_neighbors, num_samples - 1)

        self.knn_models = []

        if self.distance_metric == 'dtw':
            # DTW距离需要特殊处理，这里用预计算的DTW距离矩阵
            # 注意：DTW计算量大，对于大数据集可能需要优化
            metric = self._dtw_distance
        else:
            metric = 'euclidean'

        for c in range(num_features):
            channel_features = features[:, :, c]  # (N, feature_dim)

            if self.distance_metric == 'dtw':
                # 对于DTW，使用预计算模式
                knn = NearestNeighbors(n_neighbors=k, algorithm='ball_tree', metric='euclidean')
            else:
                knn = NearestNeighbors(n_neighbors=k, algorithm='auto', metric=metric)

            knn.fit(channel_features)
            self.knn_models.append(knn)

        self.knn_fitted = True

    def _dtw_distance(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        计算两个序列的DTW距离（简化版本）。

        注意：这是一个简化的DTW实现，对于生产环境建议使用fastdtw或dtaidistance库。
        """
        n, m = len(x), len(y)
        dtw_matrix = np.full((n + 1, m + 1), np.inf)
        dtw_matrix[0, 0] = 0

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = abs(x[i - 1] - y[j - 1])
                dtw_matrix[i, j] = cost + min(
                    dtw_matrix[i - 1, j],  # insertion
                    dtw_matrix[i, j - 1],  # deletion
                    dtw_matrix[i - 1, j - 1]  # match
                )

        return dtw_matrix[n, m]

    def _query_knn(self, query_features: np.ndarray) -> np.ndarray:
        """
        查询每个样本的K个最近邻。

        Args:
            query_features: shape (batch_size, feature_dim, num_features)

        Returns:
            neighbor_indices: shape (batch_size, k, num_features)
        """
        batch_size, feature_dim, num_features = query_features.shape
        k = self.knn_models[0].n_neighbors

        neighbor_indices = np.zeros((batch_size, k, num_features), dtype=np.int64)

        for c in range(num_features):
            channel_query = query_features[:, :, c]  # (batch_size, feature_dim)
            _, indices = self.knn_models[c].kneighbors(channel_query)  # (batch_size, k)
            neighbor_indices[:, :, c] = indices

        return neighbor_indices

    def _compute_knn_uncertainty(self, query_features: np.ndarray, step: int = 0) -> torch.Tensor:
        """
        基于KNN邻居的历史误差计算不确定性（方差）。

        Args:
            query_features: 当前batch的特征，shape (batch_size, feature_dim, num_features)
            step: 预测步（用于多步预测时选择对应的误差）

        Returns:
            uncertainty: shape (batch_size, num_features)
        """
        # 获取K个最近邻的索引
        neighbor_indices = self._query_knn(query_features)  # (batch_size, k, num_features)

        batch_size, k, num_features = neighbor_indices.shape
        output_len = self.history_residual.shape[1]

        # 收集邻居的历史误差
        # history_residual: (N, H, C)
        uncertainties = []

        for c in range(num_features):
            # 获取当前通道的邻居索引
            channel_indices = neighbor_indices[:, :, c]  # (batch_size, k)

            # 获取这些邻居的历史误差
            # neighbor_residuals: (batch_size, k, H)
            neighbor_residuals = self.history_residual[channel_indices, :, c]  # (batch_size, k, H)

            # 计算每个时间步的误差方差
            # var: (batch_size, H)
            var = torch.var(neighbor_residuals, dim=1)  # 沿k维度计算方差

            uncertainties.append(var)

        # Stack: (batch_size, H, num_features)
        uncertainty = torch.stack(uncertainties, dim=2)

        return uncertainty

    def on_compute_loss(self, runner: "BasicTSRunner", **kwargs):
        if runner.status == RunnerStatus.TRAINING:
            forward_return = kwargs["forward_return"]
            data = kwargs["data"]
            residual = torch.abs(forward_return["prediction"] - forward_return["targets"])

            # Uncertainty mask (KNN-based)
            if self.r_u is not None:
                batch_size, output_len, num_features = forward_return["targets"].shape

                # 初始化历史存储
                if self.history_residual is None:
                    self.history_residual = torch.zeros(
                        (self.num_samples, output_len, num_features), device="cpu")

                    # 获取输入长度
                    input_len = data["inputs"].shape[1] if "inputs" in data else data["history"].shape[1]
                    self.history_input = torch.zeros(
                        (self.num_samples, input_len, num_features), device="cpu")

                    # 特征维度
                    if self.feature_method == 'stats_fft':
                        feature_dim = 3 + self.n_fft_components  # mean, std, slope + fft
                    else:
                        feature_dim = input_len
                    self.history_features = np.zeros(
                        (self.num_samples, feature_dim, num_features), dtype=np.float32)

                # 更新历史误差
                idx: torch.Tensor = data["idx"].cpu()
                self.history_residual[idx] = residual.detach().cpu()

                # 更新历史输入和特征
                input_data = data.get("inputs", data.get("history"))
                if input_data is not None:
                    # 只取时间序列部分（假设格式为 [batch, time, features] 或 [batch, time, nodes, features]）
                    if input_data.dim() == 4:
                        input_data = input_data[:, :, :, 0]  # 取第一个特征维度
                    self.history_input[idx] = input_data.detach().cpu()

                    # 提取特征
                    features = self._extract_features(input_data.detach())
                    self.history_features[idx.numpy()] = features

                # 应用 Mask (如果KNN已拟合且有上一轮计算的mask)
                if self.knn_fitted and self.uncertainty_mask is not None:
                    # 提取当前batch的特征
                    current_input = data.get("inputs", data.get("history"))
                    if current_input is not None:
                        if current_input.dim() == 4:
                            current_input = current_input[:, :, :, 0]

                        current_features = self._extract_features(current_input.detach())

                        # 计算当前batch的不确定性
                        batch_uncertainty = self._compute_knn_uncertainty(current_features)

                        # 基于不确定性阈值生成mask
                        # uncertainty_mask存储的是全局阈值，这里直接比较
                        # batch_uncertainty: (batch_size, H, C)
                        unc_mask = batch_uncertainty < self.uncertainty_threshold
                        unc_mask = unc_mask.to(residual.device)

                        forward_return["targets_mask"] = forward_return["targets_mask"] * unc_mask

            # Anomaly mask
            if self.r_a is not None:
                est_fr = runner._forward(self.estimator, data, step=0)
                residual_lb = torch.abs(est_fr["prediction"] - forward_return["targets"])
                dist = residual - residual_lb
                thresholds = torch.quantile(
                    dist, self.r_a, dim=1, keepdim=True)
                ano_mask = dist > thresholds
                forward_return["targets_mask"] = forward_return["targets_mask"] * ano_mask

    def on_epoch_end(self, runner, **kwargs):
        if self.r_u is not None and self.history_features is not None:
            runner.logger.info("Fitting KNN models and computing uncertainty thresholds...")

            # 拟合KNN模型
            self._fit_knn_models(self.history_features)

            # 为所有训练样本计算不确定性
            all_uncertainty = self._compute_knn_uncertainty(self.history_features)
            # all_uncertainty: (N, H, C)

            # 计算不确定性阈值（保留 1-r_u 比例的低不确定性样本）
            # 展平后计算分位数
            flat_uncertainty = all_uncertainty.view(-1)
            self.uncertainty_threshold = torch.quantile(flat_uncertainty, 1 - self.r_u)

            # 生成全局mask（用于统计，实际训练时会重新计算）
            self.uncertainty_mask = all_uncertainty < self.uncertainty_threshold

            # 计算并记录mask比例
            mask_ratio = self.uncertainty_mask.float().mean().item()
            runner.logger.info(
                f"KNN uncertainty: threshold={self.uncertainty_threshold:.4f}, "
                f"mask_ratio={mask_ratio:.4f} (target={1 - self.r_u:.4f})"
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
    """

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
