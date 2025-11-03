import cv2
import os
from deepface import DeepFace

def recognize_from_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Camera not detected.")
        return

    # 👇 Use a safe absolute path (handles spaces too)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(base_dir, "..", "face_db")
    db_path = os.path.normpath(db_path)

    print(f" Face DB Path: {db_path}")
    if not os.path.exists(db_path):
        print("face_db folder not found! Please create it.")
        return

    print(" Camera started. Press 'q' to quit.")
    recognized_name = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        cv2.imshow("Face Recognition - Press 'q' to quit", frame)

        try:
            result = DeepFace.find(img_path=frame, db_path=db_path, enforce_detection=False)
            if len(result) > 0 and not result[0].empty:
                recognized_name = os.path.basename(result[0]["identity"][0])
                print(f"Recognized: {recognized_name}")
                break
        except Exception as e:
            print(" Detection error:", e)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Closing camera...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed successfully.")

    if recognized_name:
        print(f" Recognized as {recognized_name}")
    else:
        print("No known faces recognized.")

def recognize_from_frame(frame):
    face_db_path = "face_db"
    if not os.path.exists(face_db_path):
        cv2.putText(frame, "Face DB not found", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return frame

    try:
        result = DeepFace.find(img_path=frame, db_path=face_db_path, enforce_detection=False)
        if len(result) > 0 and len(result[0]) > 0:
            name = os.path.basename(result[0]['identity'][0])
            cv2.putText(frame, f"Recognized: {name}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Unknown", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    except Exception as e:
        cv2.putText(frame, "Detection Error", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return frame
