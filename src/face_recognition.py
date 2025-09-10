import cv2
import torch
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Load models
face_model = YOLO("models/yolov8n-face-lindevs.pt").to(device)
rec_model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

SIMILARITY_THRESHOLD = 0.7

def get_face_embeddings(img, resize_to=(160,160)):
    results = face_model(img, verbose=False, device=device)[0]
    embeddings = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face = img[y1:y2, x1:x2]
        if face.size == 0:
            continue
        face_resized = cv2.resize(face, resize_to)
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        face_tensor = torch.tensor(face_rgb).permute(2,0,1).unsqueeze(0).float() / 255.0
        face_tensor = (face_tensor - 0.5) / 0.5
        with torch.no_grad():
            emb = rec_model(face_tensor.to(device)).cpu().numpy()
        embeddings.append((emb, (x1, y1, x2, y2)))
    return embeddings

def compare_faces(emb1, emb2):
    return cosine_similarity(emb1, emb2)[0][0]
