from basicts import BasicTSLauncher
from basicts.configs import BasicTSForecastingConfig
from basicts.models.DLinear import DLinear, DLinearConfig
from basicts.models.iTransformer import iTransformerForForecasting, iTransformerConfig
from basicts.runners.callback import SelectiveLearning


def train_est_model():
    
    for output_len in [96, 192, 336, 720]:
        
        input_len = 336
        num_epochs = 100

        model_config = DLinearConfig(
            input_len=input_len,
            output_len=output_len
        )

        config = BasicTSForecastingConfig(
            model=DLinear,
            model_config=model_config,
            dataset="ETTh1",
            input_len=input_len,
            output_len=output_len,
            batch_size=64,
            learning_rate=5e-4,
            num_epochs=num_epochs,
            gpus="0"
        )

        BasicTSLauncher.launch_training(config)

def train_main_model(checkpoint_paths: dict):

    for output_len in [96, 192, 336, 720]:
        
        input_len = 336
        num_epochs = 100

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

        config = BasicTSForecastingConfig(
            model=iTransformerForForecasting,
            model_config=model_config,
            dataset="ETTh1",
            input_len=input_len,
            output_len=output_len,
            batch_size=64,
            learning_rate=5e-4,
            num_epochs=num_epochs,
            gpus="0",
            callbacks=[sl_callback]
        )

        BasicTSLauncher.launch_training(config)


if __name__ == "__main__":

    train_est_model()

    # Note: 
    # 1. You need to train the estimation model first.
    # 2. The checkpoint paths of the estimation model are put in the `checkpoint_paths` dictionary.

    est_model_checkpoint_paths = {
        96: "",
        192: "",
        336: "",
        720: "",
    }

    train_main_model(est_model_checkpoint_paths)
