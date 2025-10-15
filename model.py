import cv2
import numpy as np
import os
import pickle
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity
import time
import shutil

print("=" * 70)
print("🔧 DEEPFACE CONFIGURATION")
print("=" * 70)
print("DeepFace uses pre-trained models for face recognition")
print("Available models: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace,")
print("                  DeepID, ArcFace, Dlib, SFace")
print("=" * 70 + "\n")

class FaceRecognitionSystem:
    def __init__(self, model_name='Facenet512'):
        """
        Initialize with DeepFace
        
        Args:
            model_name: Choose from 'VGG-Face', 'Facenet', 'Facenet512', 'OpenFace', 
                       'DeepFace', 'DeepID', 'ArcFace', 'Dlib', 'SFace'
                       
        Recommended: 'Facenet512' (best accuracy) or 'ArcFace' (fast + accurate)
        """
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.model_name = model_name
        self.authorized_embeddings = []
        self.authorized_images_dir = 'authorized_faces'
        self.embeddings_path = 'authorized_embeddings_deepface.pkl'
        self.threshold = 0.4  # Cosine distance threshold (lower = more similar)
        self.detector_backend = 'opencv'  # Can be: opencv, ssd, dlib, mtcnn, retinaface
        
        # Create directory for authorized faces
        if not os.path.exists(self.authorized_images_dir):
            os.makedirs(self.authorized_images_dir)
        
        print(f"✓ Using DeepFace model: {self.model_name}")
        print(f"✓ Face detector: {self.detector_backend}")
        print(f"✓ Recognition threshold: {self.threshold}")
    
    def auto_capture_training_images(self, num_images=100, capture_interval=5):
        """Capture images from webcam - DeepFace needs fewer images"""
        cap = cv2.VideoCapture(0)
        authorized_faces = []
        count = 0
        frame_count = 0
        
        print(f"\n📸 AUTOMATED TRAINING MODE (DeepFace)")
        print("=" * 70)
        print(f"Target: {num_images} high-quality images")
        print("DeepFace uses pre-trained models, so fewer images are needed!")
        print("\nIMPORTANT Instructions:")
        print("  ✓ Be the ONLY person visible in the frame")
        print("  ✓ Vary angles: left, right, up, down")
        print("  ✓ Different expressions: smile, neutral, serious")
        print("  ✓ Vary distance from camera")
        print("  ✓ Try different lighting if possible")
        print("\nStarting in 3 seconds...")
        print("Press 'q' to stop early (minimum 30 images needed)")
        print("=" * 70)
        
        # Countdown
        for i in range(3, 0, -1):
            ret, frame = cap.read()
            if ret:
                cv2.putText(frame, f'Starting in {i}...', (frame.shape[1]//2-150, frame.shape[0]//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                cv2.imshow('DeepFace Auto Capture', frame)
                cv2.waitKey(1000)
        
        print("\n🎬 Auto-capture started!\n")
        
        while count < num_images:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            display_frame = frame.copy()
            
            if len(faces) > 1:
                cv2.putText(display_frame, '⚠ MULTIPLE FACES - Not Capturing!', (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            elif len(faces) == 0:
                cv2.putText(display_frame, '⚠ NO FACE DETECTED', (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            
            for (x, y, w, h) in faces:
                color = (0, 255, 0) if len(faces) == 1 else (0, 0, 255)
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 3)
                
                if len(faces) == 1 and frame_count % capture_interval == 0:
                    # Save full frame (DeepFace will detect and crop the face)
                    img_path = os.path.join(self.authorized_images_dir, f'authorized_{count}.jpg')
                    cv2.imwrite(img_path, frame)
                    authorized_faces.append(img_path)
                    count += 1
                    
                    cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], display_frame.shape[0]), 
                                (0, 255, 0), 15)
                    
                    if count % 20 == 0:
                        print(f"✓ Captured {count}/{num_images} images ({(count/num_images)*100:.1f}%)")
            
            # Progress bar
            progress_width = int((count / num_images) * (display_frame.shape[1] - 20))
            cv2.rectangle(display_frame, (10, display_frame.shape[0]-50), 
                         (10 + progress_width, display_frame.shape[0]-30), (0, 255, 0), -1)
            cv2.rectangle(display_frame, (10, display_frame.shape[0]-50), 
                         (display_frame.shape[1]-10, display_frame.shape[0]-30), (255, 255, 255), 2)
            
            cv2.putText(display_frame, f'Progress: {count}/{num_images}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display_frame, f'{(count/num_images)*100:.1f}% Complete', 
                       (10, display_frame.shape[0]-60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('DeepFace Auto Capture', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                if count < 30:
                    print(f"\n⚠ Warning: Only {count} images captured. Minimum 30 recommended.")
                    cont = input("Continue anyway? (yes/no): ")
                    if cont.lower() != 'yes':
                        cap.release()
                        cv2.destroyAllWindows()
                        return None
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"\n✓ Auto-capture completed: {len(authorized_faces)} images saved")
        return authorized_faces
    
    def generate_embeddings(self, image_paths):
        """Generate embeddings using DeepFace"""
        print(f"\n🧠 Generating face embeddings using {self.model_name}...")
        print("This may take a moment on first run (downloading pre-trained model)...")
        
        embeddings = []
        successful_images = []
        
        for i, img_path in enumerate(image_paths):
            try:
                # Extract embedding using DeepFace
                embedding_objs = DeepFace.represent(
                    img_path=img_path,
                    model_name=self.model_name,
                    detector_backend=self.detector_backend,
                    enforce_detection=True
                )
                
                # Get the first face's embedding
                if embedding_objs and len(embedding_objs) > 0:
                    embedding = embedding_objs[0]["embedding"]
                    embeddings.append(embedding)
                    successful_images.append(img_path)
                
                if (i + 1) % 20 == 0:
                    print(f"  Processed {i+1}/{len(image_paths)} images...")
                    
            except Exception as e:
                print(f"  ⚠ Failed to process {img_path}: {str(e)}")
                continue
        
        print(f"✓ Successfully generated {len(embeddings)} embeddings from {len(image_paths)} images")
        
        return np.array(embeddings), successful_images
    
    def train_model(self):
        """Training pipeline using DeepFace"""
        print("\n" + "=" * 70)
        print("🚀 DEEPFACE FACE RECOGNITION SYSTEM")
        print("   Using Pre-trained Deep Learning Models")
        print("=" * 70)
        
        # Clear previous authorized faces
        if os.path.exists(self.authorized_images_dir):
            shutil.rmtree(self.authorized_images_dir)
            os.makedirs(self.authorized_images_dir)
        
        # Capture images
        print("\nStep 1: Capturing your face images...")
        image_paths = self.auto_capture_training_images(num_images=100, capture_interval=5)
        
        if image_paths is None or len(image_paths) < 30:
            print("\n❌ Insufficient images captured.")
            return False
        
        # Generate embeddings
        print("\nStep 2: Generating embeddings with DeepFace...")
        embeddings, successful_images = self.generate_embeddings(image_paths)
        
        if len(embeddings) < 20:
            print(f"\n❌ Too few successful embeddings ({len(embeddings)}). Please try again.")
            return False
        
        # Normalize embeddings
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        self.authorized_embeddings = embeddings
        
        # Save embeddings
        print("\nStep 3: Saving embeddings...")
        with open(self.embeddings_path, 'wb') as f:
            pickle.dump({
                'embeddings': embeddings,
                'model_name': self.model_name,
                'image_paths': successful_images
            }, f)
        
        print("\n" + "=" * 70)
        print("✅ TRAINING COMPLETE!")
        print("=" * 70)
        print(f"Model: {self.model_name}")
        print(f"Total embeddings: {len(embeddings)}")
        print(f"Images saved in: {self.authorized_images_dir}")
        print(f"Embeddings saved: {self.embeddings_path}")
        print("=" * 70)
        
        return True
    
    def load_model(self):
        """Load pre-generated embeddings"""
        if not os.path.exists(self.embeddings_path):
            print("❌ No embeddings found")
            return False
        
        print("📂 Loading DeepFace embeddings...")
        
        with open(self.embeddings_path, 'rb') as f:
            data = pickle.load(f)
            self.authorized_embeddings = data['embeddings']
            saved_model = data['model_name']
            
            if saved_model != self.model_name:
                print(f"⚠ Warning: Embeddings were created with {saved_model}, but you're using {self.model_name}")
                print(f"  This may affect accuracy. Consider retraining with {self.model_name}.")
        
        print(f"✓ Loaded {len(self.authorized_embeddings)} authorized embeddings")
        print(f"✓ Model: {self.model_name}")
        return True
    
    def verify_face(self, frame):
        """Verify face using DeepFace"""
        try:
            # Save frame temporarily
            temp_path = 'temp_verify.jpg'
            cv2.imwrite(temp_path, frame)
            
            # Get embedding
            embedding_objs = DeepFace.represent(
                img_path=temp_path,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            if not embedding_objs or len(embedding_objs) == 0:
                return False, 0.0
            
            # Get embedding and normalize
            embedding = np.array(embedding_objs[0]["embedding"])
            embedding = embedding / np.linalg.norm(embedding)
            embedding = embedding.reshape(1, -1)
            
            # Compare with authorized embeddings
            similarities = cosine_similarity(embedding, self.authorized_embeddings)[0]
            
            # Use average of top matches
            top_k = min(5, len(similarities))
            top_similarities = np.sort(similarities)[-top_k:]
            avg_similarity = np.mean(top_similarities)
            max_similarity = np.max(similarities)
            
            # Combined score
            final_score = (avg_similarity * 0.7) + (max_similarity * 0.3)
            
            # Convert cosine similarity to distance for threshold comparison
            # Cosine similarity: 1 = identical, 0 = perpendicular, -1 = opposite
            # We want to authorize if similarity is high (distance is low)
            cosine_distance = 1 - final_score
            
            is_authorized = cosine_distance < self.threshold
            
            return is_authorized, final_score
            
        except Exception as e:
            return False, 0.0
    
    def recognize_face(self):
        """Real-time face recognition"""
        if self.authorized_embeddings is None or len(self.authorized_embeddings) == 0:
            print("❌ No embeddings loaded. Please train first.")
            return
        
        cap = cv2.VideoCapture(0)
        print("\n" + "=" * 70)
        print(f"🔒 DEEPFACE ACCESS CONTROL SYSTEM ({self.model_name})")
        print("=" * 70)
        print(f"Recognition Threshold: {self.threshold}")
        print("Position your face in front of the camera")
        print("Press 'q' to quit")
        print("Note: First recognition may be slow (model initialization)")
        print("=" * 70 + "\n")
        
        # Variables for stability
        recent_results = []
        recent_confidences = []
        max_recent = 5
        frame_count = 0
        check_interval = 10  # Check every N frames to reduce lag
        
        last_decision = None
        last_confidence = 0.0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            # Only run DeepFace verification every N frames for speed
            if frame_count % check_interval == 0 and len(faces) > 0:
                # Get the largest face
                if len(faces) > 0:
                    largest_face = max(faces, key=lambda f: f[2] * f[3])
                    x, y, w, h = largest_face
                    
                    # Extract face region with margin
                    margin = 20
                    y1 = max(0, y - margin)
                    y2 = min(frame.shape[0], y + h + margin)
                    x1 = max(0, x - margin)
                    x2 = min(frame.shape[1], x + w + margin)
                    face_region = frame[y1:y2, x1:x2]
                    
                    if face_region.size > 0:
                        is_authorized, confidence = self.verify_face(face_region)
                        
                        recent_results.append(is_authorized)
                        recent_confidences.append(confidence)
                        if len(recent_results) > max_recent:
                            recent_results.pop(0)
                            recent_confidences.pop(0)
                        
                        if len(recent_results) > 0:
                            last_decision = sum(recent_results) > len(recent_results) * 0.6
                            last_confidence = np.mean(recent_confidences)
            
            # Draw results on all frames (even non-checked ones)
            for (x, y, w, h) in faces:
                if last_decision is not None:
                    if last_decision:
                        label = "✓ ACCESS GRANTED"
                        color = (0, 255, 0)
                        status = "AUTHORIZED"
                    else:
                        label = "✗ ACCESS DENIED"
                        color = (0, 0, 255)
                        status = "UNAUTHORIZED"
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                    cv2.putText(frame, label, (x, y-15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    cv2.putText(frame, f'Similarity: {last_confidence:.1%}', (x, y+h+30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                else:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 3)
                    cv2.putText(frame, "Analyzing...", (x, y-15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            # Display status
            if last_decision is not None:
                status_color = (0, 255, 0) if last_decision else (0, 0, 255)
                status_text = "✓ AUTHORIZED USER" if last_decision else "✗ UNAUTHORIZED"
                cv2.putText(frame, status_text, (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
            
            cv2.putText(frame, f'Model: {self.model_name}', (10, frame.shape[0] - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, 'Press Q to quit', (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('DeepFace Recognition - Access Control', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    print("\n🎯 DEEPFACE FACE RECOGNITION ACCESS SYSTEM")
    print("=" * 70)
    
    print("\nAvailable Models:")
    print("1. Facenet512 (Recommended - Most Accurate)")
    print("2. ArcFace (Fast and Accurate)")
    print("3. VGG-Face (Classic, Reliable)")
    print("4. Facenet (Good Balance)")
    print("5. OpenFace (Lightweight)")
    
    model_choice = input("\nChoose model (1-5, default=1): ").strip()
    
    model_map = {
        '1': 'Facenet512',
        '2': 'ArcFace',
        '3': 'VGG-Face',
        '4': 'Facenet',
        '5': 'OpenFace',
        '': 'Facenet512'
    }
    
    model_name = model_map.get(model_choice, 'Facenet512')
    
    system = FaceRecognitionSystem(model_name=model_name)
    
    print("\n" + "=" * 70)
    print("Choose an option:")
    print("1. Train new model (capture 100 images)")
    print("2. Load existing model and run recognition")
    print("3. Train and then run recognition")
    
    choice = input("\nEnter your choice (1/2/3): ").strip()
    
    if choice == '1':
        system.train_model()
    elif choice == '2':
        if system.load_model():
            system.recognize_face()
        else:
            print("❌ No trained model found. Please train first (option 1).")
    elif choice == '3':
        if system.train_model():
            print("\n✓ Training complete! Starting recognition system...")
            input("\nPress Enter to start recognition...")
            system.recognize_face()
    else:
        print("❌ Invalid choice")

if __name__ == "__main__":
    main()