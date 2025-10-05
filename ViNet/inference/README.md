# Quick run inference


## configure environment

- tested on python 3.6 and python 3.7.12
- Fist install pytorch manually:

```
pip install torch==1.8.0+cu111 torchvision==0.9.0+cu111 torchaudio==0.8.0 -f https://download.pytorch.org/whl/torch_stable.html
```

- install the requirements in `requeriments.txt`

## Run inference

Just run `main.py`, the paths for model and video are already configured in the code.

**Output** is a `output.mp4` video with attention heatmaps and `inference_stats.log` file with some performance metrics.