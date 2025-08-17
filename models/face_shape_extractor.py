import os
import numpy as np
import mediapipe as mp
import cv2
from tqdm import tqdm
from sklearn.decomposition import PCA

class FaceShapeEmbeddingExtractor:
    def __init__(self, pca_components=512, pca_model_path=None):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)
        self.pca_components = pca_components
        self.pca = None
        if pca_model_path and os.path.exists(pca_model_path):
            self.pca = self.load_pca(pca_model_path)

    def extract_face_shape_embedding(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            return None
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        if not results.multi_face_landmarks:
            return None
        landmarks = results.multi_face_landmarks[0].landmark
        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)  # (468, 3)
        # Normalize: mean-center and scale
        coords -= coords.mean(axis=0)
        coords /= coords.std(axis=0) + 1e-6
        return coords.flatten()  # (1404,)

    def fit_pca(self, embeddings):
        self.pca = PCA(n_components=self.pca_components)
        self.pca.fit(embeddings)

    def transform_with_pca(self, embedding):
        if self.pca is None:
            raise ValueError("PCA model not fitted or loaded.")
        return self.pca.transform(embedding.reshape(1, -1))[0]

    def save_pca(self, path):
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self.pca, f)

    def load_pca(self, path):
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)

    def extract_and_save_embeddings_batch(self, image_dir, output_dir, pca_save_path=None, fit_pca_on_all=True, max_images=50000):
        os.makedirs(output_dir, exist_ok=True)
        image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        image_files = sorted(image_files)[:max_images]
        print(f"Found {len(image_files)} images to process for face shape embeddings")
        raw_embeddings = []
        valid_files = []
        # Step 1: Extract raw embeddings
        for image_file in tqdm(image_files, desc="Extracting raw face shape embeddings"):
            image_path = os.path.join(image_dir, image_file)
            embedding = self.extract_face_shape_embedding(image_path)
            if embedding is not None:
                raw_embeddings.append(embedding)
                valid_files.append(image_file)
        raw_embeddings = np.stack(raw_embeddings) if raw_embeddings else np.zeros((0, 1404), dtype=np.float32)
        print(f"Extracted {len(raw_embeddings)} valid face shape embeddings")
        # Step 2: Fit PCA if needed
        if fit_pca_on_all and len(raw_embeddings) > 0:
            self.fit_pca(raw_embeddings)
            if pca_save_path:
                self.save_pca(pca_save_path)
        # Step 3: Transform and save all embeddings
        for i, image_file in enumerate(image_files):
            output_path = os.path.join(output_dir, image_file.replace('.jpg', '.npy').replace('.jpeg', '.npy').replace('.png', '.npy').replace('.bmp', '.npy'))
            if image_file in valid_files:
                idx = valid_files.index(image_file)
                reduced = self.transform_with_pca(raw_embeddings[idx])
                np.save(output_path, reduced.astype(np.float32))
            else:
                np.save(output_path, np.zeros(self.pca_components, dtype=np.float32))
        print(f"Saved reduced face shape embeddings to {output_dir}")
        return len(valid_files) 