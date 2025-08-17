import os
import numpy as np
import mediapipe as mp
import cv2
from tqdm import tqdm

class BodyEmbeddingExtractor:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(static_image_mode=True)

    def extract_body_embedding(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            return None
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)
        if not results.pose_landmarks:
            return None
        landmarks = results.pose_landmarks.landmark
        # Extract keypoints for body shape: shoulders, hips, waist, etc.
        # Example: left/right shoulder (11, 12), left/right hip (23, 24)
        keypoints = [landmarks[i] for i in [11, 12, 23, 24]]
        coords = np.array([[kp.x, kp.y] for kp in keypoints])
        # Normalize by shoulder width
        shoulder_width = np.linalg.norm(coords[0] - coords[1])
        if shoulder_width == 0:
            return None
        coords_norm = (coords - coords[0]) / shoulder_width
        # Flatten to 1D vector
        embedding = coords_norm.flatten()
        return embedding.astype(np.float32)

    def extract_body_embeddings_batch(self, image_dir, output_dir, image_files=None):
        os.makedirs(output_dir, exist_ok=True)
        if image_files is None:
            image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"Found {len(image_files)} images to process for body embeddings")
        successful = 0
        for image_file in tqdm(image_files, desc="Extracting body embeddings"):
            image_path = os.path.join(image_dir, image_file)
            embedding = self.extract_body_embedding(image_path)
            output_path = os.path.join(output_dir, image_file.replace('.jpg', '.npy').replace('.jpeg', '.npy').replace('.png', '.npy'))
            if embedding is not None:
                np.save(output_path, embedding)
                successful += 1
            else:
                np.save(output_path, np.zeros(8, dtype=np.float32))  # 4 keypoints x 2 coords
        print(f"Successfully extracted body embeddings from {successful}/{len(image_files)} images")
        return successful 