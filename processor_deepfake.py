import numpy as np
import torch
from PIL import Image
import cv2
import mediapipe as mp
from transformers import ProcessorMixin


class DeepFakeProcessor(ProcessorMixin):

    def __init__(self,
                 im_size=224,   # 🔥 changed from 112 to 224
                 mean=[0.485, 0.456, 0.406],
                 std=[0.229, 0.224, 0.225]):

        self.im_size = im_size
        self.mean = mean
        self.std = std

        # Initialize MediaPipe Face Detector
        self.mp_face = mp.solutions.face_detection
        self.face_detector = self.mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )

    # -------------------------------------------------
    # Preprocess Frame
    # -------------------------------------------------
    def preprocess_frame(self, frame):

        frame = Image.fromarray(frame)

        # 🔥 High quality resize
        frame = frame.resize((self.im_size, self.im_size), Image.BICUBIC)

        frame = np.array(frame).astype(np.float32) / 255.0
        frame = (frame - np.array(self.mean)) / np.array(self.std)
        frame = frame.transpose(2, 0, 1)

        return torch.tensor(frame, dtype=torch.float32)

    # -------------------------------------------------
    # Extract Face Using MediaPipe
    # -------------------------------------------------
    def extract_face(self, image):

        results = self.face_detector.process(image)

        if results.detections:
            detection = results.detections[0]
            bbox = detection.location_data.relative_bounding_box

            h, w, _ = image.shape

            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            x2 = x1 + width
            y2 = y1 + height

            # Add padding
            padding = 30
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)

            face = image[y1:y2, x1:x2]

            # If crop failed, fallback
            if face.size != 0:
                return face

        # fallback if no face detected
        return image

    # -------------------------------------------------
    # Extract Frames From Video
    # -------------------------------------------------
    def extract_frames(self, video_path, sequence_length=20):

        frames = []
        vidObj = cv2.VideoCapture(video_path)

        total_frames = int(vidObj.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(1, total_frames // sequence_length)

        count = 0
        success = True

        while success and len(frames) < sequence_length:
            success, image = vidObj.read()

            if success and count % interval == 0:

                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # 🔥 Face extraction enabled
                image = self.extract_face(image)

                processed_frame = self.preprocess_frame(image)
                frames.append(processed_frame)

            count += 1

        vidObj.release()

        # Padding if fewer frames
        while len(frames) < sequence_length:
            frames.append(
                frames[-1] if frames else
                torch.zeros((3, self.im_size, self.im_size))
            )

        frames = torch.stack(frames)
        frames = frames.unsqueeze(0)

        return frames

    # -------------------------------------------------
    # Call Method
    # -------------------------------------------------
    def __call__(self, video_path=None, frames=None, return_tensors="pt", **kwargs):

        if video_path is not None:
            processed_frames = self.extract_frames(video_path)

        elif frames is not None:
            processed_frames = torch.stack(
                [self.preprocess_frame(frame) for frame in frames]
            ).unsqueeze(0)

        else:
            raise ValueError("Either video_path or frames must be provided")

        return {"pixel_values": processed_frames}
