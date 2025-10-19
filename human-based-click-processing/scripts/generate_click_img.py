import os
import random
import numpy as np
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm
import scipy.stats
import yaml

from data import VideoIterator, ClickAnnotation, file_loader

class PATHS:
    
    config_path = "config.yaml"

    @classmethod
    def load_config(cls):
        """Load paths from YAML file"""
        with open(cls.config_path, "r") as file:
            config = yaml.safe_load(file)

        cls.video_name = config["video_name"]
        cls.video_path = config["video_path"].format(video_name=cls.video_name)
        cls.annotation_path = config["annotation_path"]
        cls.save_dirs = config["save_dirs"]

    # load clicks from path
    @classmethod
    def load_clicks(cls):
        user_folders = [f for f in os.listdir(cls.annotation_path) if os.path.isdir(os.path.join(cls.annotation_path, f))]
        all_clicks = []
        for i, user_folder in enumerate(user_folders):
            clicks = file_loader(os.path.join(cls.annotation_path, user_folder, cls.video_name))
            all_clicks.append(clicks)
        
        return all_clicks
    
    def set_video_name(cls, new_name):
        cls.video_path = cls.video_path.replace(cls.video_name, new_name)
        cls.video_name = new_name


    @classmethod
    def user_names(cls):
        return [f for f in os.listdir(cls.annotation_path) if os.path.isdir(os.path.join(cls.annotation_path, f))]
    
    @classmethod
    def video_names(cls):
        return [f for f in os.listdir(os.path.join(cls.annotation_path, cls.user_names()[0])) if os.path.isdir(os.path.join(cls.annotation_path, cls.user_names()[0], f))]

PATHS.load_config()