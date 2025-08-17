import os
import cv2
import numpy as np
import face_recognition
from tqdm import tqdm
import pickle

class FaceEmbeddingExtractor:
    def __init__(self, model_name="face_recognition"):
        """
        Initialize face embedding extractor
        Args:
            model_name: "face_recognition" or "dlib" for different models
        """
        self.model_name = model_name
        
    def extract_face_embedding(self, image_path):
        """
        Extract face embedding from a single image
        Args:
            image_path: Path to the image
        Returns:
            face_embedding: 128-dimensional face embedding or None if no face found
        """
        try:
            # Load image
            image = face_recognition.load_image_file(image_path)
            
            # Find face locations
            face_locations = face_recognition.face_locations(image)
            
            if len(face_locations) == 0:
                return None
            
            # Get face encodings (embeddings)
            face_encodings = face_recognition.face_encodings(image, face_locations)
            
            if len(face_encodings) == 0:
                return None
            
            # Use the first face found (most prominent)
            face_embedding = face_encodings[0]
            
            return face_embedding
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def extract_face_embeddings_batch(self, image_dir, output_dir, image_files=None):
        """
        Extract face embeddings from all images in a directory or a provided list
        Args:
            image_dir: Directory containing images
            output_dir: Directory to save face embeddings
            image_files: Optional list of image filenames to process
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all image files if not provided
        if image_files is None:
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            image_files = []
            for ext in image_extensions:
                image_files.extend([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
        
        print(f"Found {len(image_files)} images to process")
        
        # Process each image
        successful_extractions = 0
        for image_file in tqdm(image_files, desc="Extracting face embeddings"):
            image_path = os.path.join(image_dir, image_file)
            face_embedding = self.extract_face_embedding(image_path)
            
            if face_embedding is not None:
                # Save embedding
                output_path = os.path.join(output_dir, 
                                         image_file.replace('.jpg', '.npy')
                                                   .replace('.jpeg', '.npy')
                                                   .replace('.png', '.npy')
                                                   .replace('.bmp', '.npy'))
                np.save(output_path, face_embedding)
                successful_extractions += 1
            else:
                # Save a zero embedding for images without faces
                output_path = os.path.join(output_dir, 
                                         image_file.replace('.jpg', '.npy')
                                                   .replace('.jpeg', '.npy')
                                                   .replace('.png', '.npy')
                                                   .replace('.bmp', '.npy'))
                zero_embedding = np.zeros(128, dtype=np.float32)
                np.save(output_path, zero_embedding)
        
        print(f"Successfully extracted face embeddings from {successful_extractions}/{len(image_files)} images")
        
        return successful_extractions

def main():
    """Example usage"""
    extractor = FaceEmbeddingExtractor()
    
    # Extract face embeddings from Polyvore dataset
    image_dir = "data/raw/polyvore/images"
    output_dir = "data/processed/face_embeddings"
    
    if os.path.exists(image_dir):
        extractor.extract_face_embeddings_batch(image_dir, output_dir)
    else:
        print(f"Image directory {image_dir} not found. Please download the dataset first.")

if __name__ == "__main__":
    main() 