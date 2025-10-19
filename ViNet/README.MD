# ViNet

## configure environment

- tested on python 3.6 and python 3.7.12
- Fist install pytorch manually:

```
pip install torch==1.8.0+cu111 torchvision==0.9.0+cu111 torchaudio==0.8.0 -f https://download.pytorch.org/whl/torch_stable.html
```

- install the requirements in `requeriments.txt`

## Run inference

Go inside `inference/` folder and run `main.py`.

You can configure the paths and parameters there.

## Training

### desired organization:

```
dataset/
    train/
        Jundiai_HSV#Block01-2024-02-28-15-06-34-538/
            fixation/*.npy
            images/*.jpg
            maps/*.jpg
    val/
```

### run train

...



> Original Repo: https://github.com/samyak0210/ViNet.git