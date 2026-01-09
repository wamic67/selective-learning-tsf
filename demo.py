from basicts import BasicTSLauncher
from basicts.configs import BasicTSForecastingConfig
from basicts.models.DLinear import DLinear, DLinearConfig
from basicts.models.iTransformer import iTransformerForForecasting, iTransformerConfig
from basicts.runners.callback import SelectiveLearning
from sl_MCdopout import SelectiveLearning
# from sl_idx import SelectiveLearning
# from sl_KNN import SelectiveLearning
# from sl_DualBranch import SelectiveLearning
# from sl_noMaska import SelectiveLearning
# from sl_GradientNorm import SelectiveLearning
def train_est_model():
    
    for output_len in [96, 192, 336, 720]:
        
        input_len = 336
        num_epochs = 1

        model_config = DLinearConfig(
            input_len=input_len,
            output_len=output_len
        )

        config = BasicTSForecastingConfig(
            model=DLinear,
            model_config=model_config,
            dataset_name="ETTh1",
            input_len=input_len,
            output_len=output_len,
            batch_size=64,#原本是64
            optimizer_params={"lr": 5e-4},
            num_epochs=num_epochs,
            gpus="0"
        )

        BasicTSLauncher.launch_training(config)

def train_main_model(checkpoint_paths: dict):

    for output_len in [96, 192]:
        
        input_len = 336
        num_epochs = 5

        model_config = iTransformerConfig(
            input_len=input_len,
            output_len=output_len,
            num_features=7
        )

        estimator = DLinear(DLinearConfig(
            input_len=input_len, output_len=output_len))
        
        sl_callback = SelectiveLearning(
		    r_u=0.3, # uncertainty masking ratio
		    r_a=0.3, # anomaly masking ratio
		    estimator=estimator, # estimation model
		    ckpt_path=checkpoint_paths[output_len] # .pt file
	    )
        # sl_callback = SelectiveLearningKNN(
        #     r_u=0.3,  # 掩盖30%高不确定性样本
        #     k_neighbors=20,  # 使用20个最近邻
        #     n_fft_components=3,  # 提取3个FFT分量
        #     distance_metric='euclidean',
        #     feature_method='stats_fft'
        # )

        config = BasicTSForecastingConfig(
            model=iTransformerForForecasting,
            model_config=model_config,
            dataset_name="ETTh1",
            input_len=input_len,
            output_len=output_len,
            batch_size=128,
            # batch_size=64,
            optimizer_params={"lr": 5e-4},
            num_epochs=num_epochs,
            gpus="0",
            callbacks=[sl_callback]
        )

        BasicTSLauncher.launch_training(config)


if __name__ == "__main__":

    # train_est_model()

    # Note:
    # 1. You need to train the estimation model first.
    # 2. The checkpoint paths of the estimation model are put in the `checkpoint_paths` dictionary.

    est_model_checkpoint_paths = {
        96: r"E:\AAAProjectPractice\selective-learning\selective-learning\checkpoints\DLinear\ETTh1_100_336_96\8a4e38fd745351734a9629e3b6cd10cf\DLinear_best_val_MAE.pt",
        192: r"E:\AAAProjectPractice\selective-learning\selective-learning\checkpoints\DLinear\ETTh1_100_336_192\33acbea41c73fa63655a468b544e87e0\DLinear_best_val_MAE.pt",
        336: r"E:\AAAProjectPractice\selective-learning\selective-learning\checkpoints\DLinear\ETTh1_100_336_336\72a8e2d1a39fc19338867e9bf5de8e0a\DLinear_best_val_MAE.pt",
        720: r"E:\AAAProjectPractice\selective-learning\selective-learning\checkpoints\DLinear\ETTh1_100_336_720\53bc08913b969f4ad8906c1c49793c45\DLinear_best_val_MAE.pt",
    }

    train_main_model(est_model_checkpoint_paths)
