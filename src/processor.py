import os
import cv2
from .face_recognition import get_face_embeddings, compare_faces, SIMILARITY_THRESHOLD

def process_images(data_dir, ref_embeddings, output_dir, mode="individually", progress_callback=None):
    """
    data_dir: dossier d'images à analyser
    ref_embeddings: liste d'embeddings des visages de référence (sélectionnés dans le GUI)
    mode: "individually" | "together"
    """
    os.makedirs(output_dir, exist_ok=True)

    # Charger toutes les images du dataset
    image_files = [f for f in os.listdir(data_dir) if f.lower().endswith((".jpg",".png",".jpeg"))]

    matched_files = []
    total = len(image_files)

    for idx, fname in enumerate(image_files):
        img = cv2.imread(os.path.join(data_dir, fname))
        embeddings = get_face_embeddings(img)

        if not embeddings:
            continue

        # Vérifie si les embeddings de référence matchent
        found_refs = set()
        for ref_idx, ref_emb in enumerate(ref_embeddings):
            for emb, (x1, y1, x2, y2) in embeddings:
                sim = compare_faces(ref_emb, emb)
                if sim > SIMILARITY_THRESHOLD:
                    found_refs.add(ref_idx)
                    # Annoter
                    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(img, f"{sim:.2f}", (x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Mode logique
        if mode == "individually" and found_refs:
            out_path = os.path.join(output_dir, fname)
            cv2.imwrite(out_path, img)
            matched_files.append(out_path)
        elif mode == "together" and len(found_refs) == len(ref_embeddings):
            out_path = os.path.join(output_dir, fname)
            cv2.imwrite(out_path, img)
            matched_files.append(out_path)

        if progress_callback:
            progress_callback(int((idx+1)/total*100))

    return matched_files
