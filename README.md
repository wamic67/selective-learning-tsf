# <div align="center"> Selective Learning for Deep Time Series Forecasting</div>

Official code for the paper: Selective Learning for Deep Time Series Forecasting.

## 📌 Abstract

![img.png](images/arch.png)

## 🛠️ Usage

The selective learning is implemented in the `./basicts/runners/runner_zoo/selective_tsf_runner.py` and `./basicts/metrics/selective_mse.py` file.

1. Environments 
    
    You can install PyTorch following the instruction in [PyTorch](https://pytorch.org/get-started/locally/). For example:
    ```bash
    pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 torchaudio==0.10.0 -f https://download.pytorch.org/whl/torch_stable.html
    ```
    After ensuring that PyTorch is installed correctly, you can install other dependencies via:

    ```bash
    pip install -r requirements.txt
    ```

2. Prepare dataset. We provide ETT datasets due to the space limitation. You can download other datasets from the BasicTS repository and put them in the `./datasets` folder.

3. Run
   
   First, train the estimation model with standard pipeline by:
   ```bash
   python./experiments/train.py -cfg 'baselines/$EST_MODEL$/$DATASET$.py' -g 0
   ```

    Please replace `$EST_MODEL$` and `$DATASET$` with the model and dataset name you want to use. We recommend DLinear as the estimation model. You can edit `-g` in the command line to run on your own hardware. The training logs and parameters of the best model are saved in checkpoints.

   Second, train the model with selective learning by:
   ```bash
   python ./experiments/train.py -cfg 'baselines/$MODEL$/$DATASET$_sel.py' -g 0
   ```

   The configuration file `$DATASET$_sel.py` contains the following additional parameters. **Please replace `CFG.TRAIN.EST_MODEL.CKPT_PATH` with your checkpoint path before running.** We provide the configuration of ETT datasets as demos.

   ```python
    CFG.TRAIN.LOSS = selective_mse
    CFG.TRAIN.UNCERTAINTY_MASK_RATIO = 0.1
    CFG.TRAIN.ANOMALY_MASK_RATIO = 0.1
    CFG.TRAIN.EST_MODEL = EasyDict()
    EST_MODEL_ARCH = DLinear # or other model
    CFG.TRAIN.EST_MODEL.CKPT_PATH = 'checkpoints/DLinear/...'
   ```
   
   Third, you can run to evaluate the model or conduct the zero-shot forecasting experiments:
   ```bash
   python./experiments/evaluate.py -cfg 'baselines/$MODEL$/$DATASET$_sel.py' -ckpt 'checkpoints/$MODEL$/...' -g 0
   ```

## 📈 Result

![img.png](images/main_result.png)
