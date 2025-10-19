import os
import random

import numpy as np
import cv2
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

from data import ClickAnnotation, VideoIterator

class ClickRender:

    def __init__(self, clicks: ClickAnnotation, video_path: str):

        num_colors = len(clicks.annotators)
        self.colors = {i: col for i, col in enumerate(random_colors(num_colors))}
        self.video_path = video_path
        self.clicks = clicks

    def render_frame(self, frame, points):
        input_prob = np.zeros(frame.shape)

        # draw each point
        for i, point in enumerate(points):
            point = list(map(int, point))
            input_prob = cv2.circle(input_prob, point, 30, self.colors[i], -1).astype('uint8')

        frame = cv2.addWeighted(input_prob, 0.3, frame, 0.7, 0)
        return frame

    def render_click_on_video(self, show=True, save=False):
        """
        Iterate through the video frames and display it.

        Args:
            show: If show is True the video will be displayed on screen
            save: If True the video will be saved
        """

        num_annotators = len(self.clicks.annotators)
        users_color = random_colors(num_annotators)

        video_iterator = VideoIterator(self.video_path)
        for frame, click in zip(video_iterator, self.clicks):

            frame = self.render_frame(frame, click)

            if show:
                cv2.imshow('Video', frame)
                if cv2.waitKey(27) & 0xFF == ord('q'):
                    break

        if save:
            pass

        if show: cv2.destroyAllWindows()

    def plot_points_distribution(self):
        """
        Uses KDE to plot the points distribution.
        """

        df = self.clicks.clicks
        df_long = pd.concat(
            [df[[f'x_{i}', f'y_{i}']].rename(columns={f'x_{i}': 'x', f'y_{i}': 'y'}).assign(user=f'id_{i}')
             for i in range(len(self.clicks.annotators))], ignore_index=True)

        # Plot
        sns.kdeplot(data=df_long, x='x', y='y', hue='user')
        plt.show()


class RenderMaps:
    def __init__(self, maps_path: str, video_path: str):
        """
        Render attention maps in the image.
        """
        self.maps_path = maps_path
        self.video = VideoIterator(video_path)

    @staticmethod
    def plot_map_on_frame(input_prob, frame):

        if input_prob.shape[0:1] != frame.shape[0:1]:
            input_prob = cv2.resize(input_prob, (frame.shape[1], frame.shape[0]))
        heatmap_img = cv2.applyColorMap(input_prob, cv2.COLORMAP_JET)
        frame = cv2.addWeighted(heatmap_img, 0.35, frame, 0.65, 0)

        return frame

    def render_map(self, display=True, save=False, infer_model1_path=None, infer_model2_path=None):
        resize_factor = 0.5
        if save:
            save_path = os.path.join(
                os.path.dirname(os.path.abspath(self.video.video_path)),
                os.path.basename(self.video.video_path).split('.')[0] + '_with_maps.mp4')

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            frame_width = int(self.video.width * resize_factor) * 2
            frame_height = int(self.video.height * resize_factor)

            if infer_model1_path or infer_model2_path:
                frame_height = int(self.video.height * resize_factor)*2

            out = cv2.VideoWriter(save_path, fourcc, 30, (frame_width, frame_height))

        for frame in self.video:
            font = cv2.FONT_HERSHEY_SIMPLEX
            if self.video.current_frame > 1200: break # REMOVERRR

            # only the maps and original ploted
            gt_path = os.path.join(self.maps_path, f"{self.video.current_frame - 1}.npy")
            gt = np.load(gt_path)  # input probability
            frame_gt = RenderMaps.plot_map_on_frame(gt, frame)

            frame_gt = cv2.putText(frame_gt, 'Ground Truth', (50,50), font,  
                                   3, (0, 255, 0), 2, cv2.LINE_AA)
            frame_text = frame.copy()
            frame_text = cv2.putText(frame_text, 'Original', (50,50), font,  
                                   3, (0, 255, 0), 2, cv2.LINE_AA)

            concat_frame = np.hstack([frame_text, frame_gt])
            concat_frame = cv2.resize(concat_frame, (0, 0), fx=resize_factor, fy=resize_factor)

            if infer_model1_path:
                inference1_path = os.path.join(infer_model1_path, f"{self.video.current_frame:04}.png")
                inference1 = cv2.imread(inference1_path)
                frame_inf1 = RenderMaps.plot_map_on_frame(inference1, frame)
                frame_inf1 = cv2.putText(frame_inf1, 'ViNet', (50,50), font, 3, (0, 255, 0), 2, cv2.LINE_AA)

                if infer_model2_path:
                    inference2_path = os.path.join(infer_model2_path, f"{self.video.current_frame:05}.png")
                    inference2 = cv2.imread(inference2_path)
                    frame_inf2 = RenderMaps.plot_map_on_frame(inference2, frame)
                    frame_inf2 = cv2.putText(frame_inf2, 'pre-train', (50,50), font, 3, (0, 255, 0), 2, cv2.LINE_AA)
                    concat_inferences = np.hstack([frame_inf1, frame_inf2])
                else:
                    concat_inferences = np.hstack([frame_inf1, np.zeros_like(frame_inf1)])

                concat_inferences = cv2.resize(concat_inferences, (0, 0), fx=resize_factor, fy=resize_factor)
                concat_frame = np.vstack([concat_frame, concat_inferences])

            if display:
                cv2.imshow('Video', concat_frame)
                if cv2.waitKey(25) & 0xFF == ord('q'):
                    cv2.destroyAllWindows()
                    display = False
                    if not save:
                        break
            if save:
                out.write(concat_frame)

        if save:
            out.release()
        if display:
            cv2.destroyAllWindows()

def random_colors(num_colors):
    """
    Generate random colors (RGB).
    """
    return [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in range(num_colors)]