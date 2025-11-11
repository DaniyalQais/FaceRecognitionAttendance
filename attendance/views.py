import sys
# Fix Unicode encoding issues on Windows
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

from django.shortcuts import render
from django.http import JsonResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from attendance.models import AttendanceLog
from django.utils import timezone
import cv2
import os
import face_recognition
import numpy as np
import tempfile
from PIL import Image as PILImage
import dlib
try:
    from deepface import DeepFace  # optional, for emotion detection
    _deepface_available = True
except Exception:
    _deepface_available = False
try:
    import face_recognition_models
    face_recognition_model = face_recognition_models.face_recognition_model_location()
    pose_predictor_68_point = face_recognition_models.pose_predictor_model_location()
    face_encoder = dlib.face_recognition_model_v1(face_recognition_model)
    predictor_68_point = dlib.shape_predictor(pose_predictor_68_point)
    dlib_available = True
except Exception as e:
    print(f"Warning: Could not load dlib models: {e}")
    dlib_available = False
    face_encoder = None
    predictor_68_point = None


def home(request):
    return render(request, 'attendance/home.html')

def attendance_logs(request):
    """
    Display attendance logs page with all recognition events.
    """
    from django.core.paginator import Paginator
    
    logs = AttendanceLog.objects.all().order_by('-timestamp')
    
    # Pagination - 50 records per page
    paginator = Paginator(logs, 50)
    page_number = request.GET.get('page', 1)
    page_obj = paginator.get_page(page_number)
    
    # Get statistics
    total_logs = logs.count()
    unique_names = logs.values_list('recognized_name', flat=True).distinct().count()
    
    # Get recent logs (last 10)
    recent_logs = logs[:10]
    
    context = {
        'page_obj': page_obj,
        'logs': page_obj,
        'total_logs': total_logs,
        'unique_names': unique_names,
        'recent_logs': recent_logs,
    }
    
    return render(request, 'attendance/logs.html', context)

def get_face_db_path():
    """Get the face database path."""
    from pathlib import Path
    if hasattr(settings, 'BASE_DIR'):
        base_dir = settings.BASE_DIR
        if isinstance(base_dir, Path):
            face_db_path = str(base_dir / 'face_db')
        else:
            face_db_path = os.path.join(str(base_dir), 'face_db')
    else:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        face_db_path = os.path.join(base_dir, 'face_db')
    return os.path.normpath(face_db_path)

def load_known_faces():
    """Load known faces from the face_db directory. Returns (encodings, names)."""
    face_db_path = get_face_db_path()
    
    if not os.path.exists(face_db_path):
        print(f"ERROR: Face database path does not exist: {face_db_path}")
        return [], []
    
    known_encodings = []
    known_names = []
    
    print(f"Loading known faces from database at: {face_db_path}")
    image_files = [f for f in os.listdir(face_db_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Found {len(image_files)} image file(s): {image_files}")
    
    if not image_files:
        print("ERROR: No image files found in face_db folder")
        return [], []
    
    for file in image_files:
        img_path = os.path.join(face_db_path, file)
        print(f"Processing image: {file}")
        try:
            # Load with PIL first (most compatible with face_recognition/dlib)
            try:
                pil_img = PILImage.open(img_path)
                # Convert to RGB if needed
                if pil_img.mode != 'RGB':
                    pil_img = pil_img.convert('RGB')
                # Convert PIL to numpy array (this is what face_recognition expects)
                image = np.array(pil_img)
                print(f"  - Image loaded via PIL, shape: {image.shape}, dtype: {image.dtype}")
            except Exception as pil_error:
                print(f"  - PIL load failed: {pil_error}, trying OpenCV...")
                # Fallback to OpenCV
                cv_image = cv2.imread(img_path)
                if cv_image is not None:
                    image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                    print(f"  - Image loaded via OpenCV, shape: {image.shape}")
                else:
                    # Last resort: face_recognition's loader
                    image = face_recognition.load_image_file(img_path)
                    print(f"  - Image loaded via face_recognition, shape: {image.shape}")
            
            # Ensure the image is properly formatted for dlib
            # dlib expects uint8 RGB image that's contiguous in memory
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            
            # Make sure it's contiguous and in the right format
            if not image.flags['C_CONTIGUOUS']:
                image = np.ascontiguousarray(image, dtype=np.uint8)
            
            # Verify shape (should be height, width, 3 for RGB)
            if len(image.shape) != 3 or image.shape[2] != 3:
                print(f"  - ERROR: Image shape is {image.shape}, expected (H, W, 3)")
                continue
            
            # Detect faces - try OpenCV DNN face detector first (works on Windows)
            face_locations = None
            
            # Try OpenCV DNN face detector as primary method (more reliable on Windows)
            try:
                # Load OpenCV DNN face detector
                prototxt_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                if os.path.exists(prototxt_path):
                    face_cascade = cv2.CascadeClassifier(prototxt_path)
                    # Convert RGB to grayscale for Haar cascade
                    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                    
                    if len(faces) > 0:
                        # Convert OpenCV format (x, y, w, h) to face_recognition format (top, right, bottom, left)
                        face_locations = []
                        for (x, y, w, h) in faces:
                            # face_recognition uses (top, right, bottom, left)
                            face_locations.append((y, x + w, y + h, x))
                        print(f"  - Faces detected (OpenCV Haar Cascade): {len(face_locations)}")
            except Exception as cv_error:
                print(f"  - OpenCV detector failed: {str(cv_error)}")
            
            # Fallback to face_recognition HOG if OpenCV didn't work
            if not face_locations:
                try:
                    face_locations = face_recognition.face_locations(image, model='hog')
                    print(f"  - Faces detected (HOG model): {len(face_locations)}")
                except RuntimeError as hog_error:
                    error_msg = str(hog_error)
                    print(f"  - HOG model error: {error_msg}")
                    # Try CNN as last resort
                    if "Unsupported image type" in error_msg:
                        print(f"  - Trying CNN model as last resort...")
                        try:
                            face_locations = face_recognition.face_locations(image, model='cnn')
                            print(f"  - Faces detected (CNN model): {len(face_locations)}")
                        except Exception as cnn_error:
                            print(f"  - CNN model also failed: {str(cnn_error)}")
            
            if not face_locations:
                print(f"  - WARNING: No faces detected in {file}. The image may need better lighting or a clearer face. Skipping this image.")
                continue
            
            # Get encodings for detected faces using dlib directly
            enc = None
            
            if dlib_available and face_encoder and predictor_68_point:
                try:
                    # Try multiple image formats to find one dlib accepts
                    image_formats_to_try = []
                    
                    # Format 1: face_recognition loader
                    try:
                        fr_img = face_recognition.load_image_file(img_path)
                        # Ensure it's exactly as dlib expects
                        if fr_img.dtype != np.uint8:
                            fr_img = fr_img.astype(np.uint8)
                        if not fr_img.flags['C_CONTIGUOUS']:
                            fr_img = np.ascontiguousarray(fr_img, dtype=np.uint8)
                        image_formats_to_try.append(("face_recognition loader", fr_img))
                    except:
                        pass
                    
                    # Format 1b: Try loading as numpy and converting through PIL again
                    try:
                        # Load with PIL, save to bytes, reload - sometimes fixes format issues
                        from io import BytesIO
                        pil_temp = PILImage.open(img_path).convert('RGB')
                        img_bytes = BytesIO()
                        pil_temp.save(img_bytes, format='PNG')
                        img_bytes.seek(0)
                        reloaded = PILImage.open(img_bytes)
                        reloaded_array = np.array(reloaded, dtype=np.uint8, order='C')
                        if reloaded_array.flags['C_CONTIGUOUS'] and len(reloaded_array.shape) == 3:
                            image_formats_to_try.append(("PIL reloaded", reloaded_array))
                    except Exception as reload_error:
                        print(f"  - PIL reload failed: {str(reload_error)}")
                        pass
                    
                    # Format 2: Ensure our PIL image is in the exact format dlib expects
                    # Create a fresh, properly formatted copy
                    img_copy = np.array(image, dtype=np.uint8, order='C')
                    if not img_copy.flags['C_CONTIGUOUS']:
                        img_copy = np.ascontiguousarray(img_copy, dtype=np.uint8)
                    # Ensure it's RGB (height, width, 3)
                    if len(img_copy.shape) == 3 and img_copy.shape[2] == 3:
                        image_formats_to_try.append(("PIL copy (C-contiguous)", img_copy))
                    
                    # Format 3: Try BGR to RGB conversion (sometimes helps with dlib)
                    try:
                        cv_img_bgr = cv2.imread(img_path)
                        if cv_img_bgr is not None:
                            cv_img_rgb = cv2.cvtColor(cv_img_bgr, cv2.COLOR_BGR2RGB)
                            cv_img_rgb = np.ascontiguousarray(cv_img_rgb, dtype=np.uint8)
                            image_formats_to_try.append(("OpenCV BGR->RGB", cv_img_rgb))
                    except:
                        pass
                    
                    # Convert face locations to dlib rectangles
                    dlib_faces = []
                    for (top, right, bottom, left) in face_locations:
                        rect = dlib.rectangle(int(left), int(top), int(right), int(bottom))
                        dlib_faces.append(rect)
                    
                    # Try encoding with each image format
                    encodings_list = []
                    for format_name, img_to_try in image_formats_to_try:
                        if encodings_list:  # If we already got encodings, skip
                            break
                        for rect in dlib_faces:
                            try:
                                # Get landmarks
                                landmarks = predictor_68_point(img_to_try, rect)
                                # Compute face descriptor (encoding)
                                face_descriptor = face_encoder.compute_face_descriptor(img_to_try, landmarks, num_jitters=1)
                                encodings_list.append(np.array(face_descriptor))
                                print(f"  - Face encoding generated using {format_name}")
                                break  # Success with this format
                            except Exception as desc_error:
                                # Try next format
                                continue
                    
                    if encodings_list:
                        enc = encodings_list
                except Exception as dlib_error:
                    print(f"  - Dlib direct encoding failed: {str(dlib_error)}")
            
            # Fallback to face_recognition if dlib direct method didn't work
            if not enc or len(enc) == 0:
                try:
                    fr_image = face_recognition.load_image_file(img_path)
                    enc = face_recognition.face_encodings(fr_image, face_locations)
                    if enc and len(enc) > 0:
                        print(f"  - Face encodings generated using face_recognition loader")
                except Exception as enc_error:
                    print(f"  - Face recognition fallback also failed: {str(enc_error)}")
            
            if not enc or len(enc) == 0:
                print(f"  - ERROR: All encoding methods failed for {file}")
                print(f"  - This is a known dlib compatibility issue on Windows.")
                print(f"  - Possible solutions:")
                print(f"    1. Try reinstalling dlib: pip uninstall dlib && pip install dlib")
                print(f"    2. Try installing dlib from conda: conda install -c conda-forge dlib")
                print(f"    3. Ensure you have Visual C++ redistributables installed")
                continue
            
            if enc:
                known_encodings.append(enc[0])
                name = os.path.splitext(file)[0]
                known_names.append(name)
                print(f"  - SUCCESS: Loaded face: {name}")
            else:
                print(f"  - WARNING: Could not generate encoding for {file}")
        except Exception as e:
            print(f"  - ERROR: Could not process image {file}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    return known_encodings, known_names

def start_recognition(request):
    """
    Returns the camera page for face recognition.
    """
    face_db_path = get_face_db_path()
    error_message = None
    
    if not os.path.exists(face_db_path):
        error_message = f'Face database folder not found at: {face_db_path}'
        print(f"ERROR: {error_message}")
    else:
        # Check if there are any images
        image_files = [f for f in os.listdir(face_db_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if not image_files:
            error_message = 'No image files found in face_db folder. Please add at least one .jpg, .png, or .jpeg image with a clear face.'
            print(f"ERROR: {error_message}")
        else:
            # Try to load faces to verify they're valid
            known_encodings, known_names = load_known_faces()
            if not known_encodings:
                error_message = 'No valid face images found in database. Please add at least one image with a clear face to face_db folder. Make sure the images contain clearly visible faces facing the camera.'
                print(f"ERROR: {error_message}")
                print(f"Found {len(image_files)} image file(s), but none contained detectable faces.")
    
    # Always render the page, but pass error message if there is one
    return render(request, 'attendance/camera.html', {'error_message': error_message})

@csrf_exempt
@require_http_methods(["POST"])
def recognize_face(request):
    """
    Endpoint to recognize faces from an uploaded image.
    Accepts POST request with 'image' file.
    """
    try:
        # Check if image is provided
        if 'image' not in request.FILES:
            return JsonResponse({'error': 'No image provided'}, status=400)
        
        # Load known faces
        known_encodings, known_names = load_known_faces()
        
        if not known_encodings:
            return JsonResponse({'error': 'No valid faces found in database'}, status=400)
        
        # Read uploaded image - use OpenCV for better compatibility
        uploaded_file = request.FILES['image']
        
        # Save uploaded file temporarily to read with OpenCV
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            for chunk in uploaded_file.chunks():
                tmp_file.write(chunk)
            tmp_path = tmp_file.name
        
        try:
            # Load with PIL first (most compatible with face_recognition/dlib)
            try:
                pil_img = PILImage.open(tmp_path)
                if pil_img.mode != 'RGB':
                    pil_img = pil_img.convert('RGB')
                image = np.array(pil_img)
            except Exception as pil_error:
                print(f"PIL load failed: {pil_error}, trying OpenCV...")
                # Fallback to OpenCV
                cv_image = cv2.imread(tmp_path)
                if cv_image is not None:
                    image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                else:
                    image = face_recognition.load_image_file(tmp_path)
            
            # Ensure the image is properly formatted for dlib
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            
            if not image.flags['C_CONTIGUOUS']:
                image = np.ascontiguousarray(image, dtype=np.uint8)
            
            # Verify shape
            if len(image.shape) != 3 or image.shape[2] != 3:
                return JsonResponse({
                    'error': f'Invalid image format. Expected RGB image, got shape: {image.shape}'
                }, status=400)
            
            # Detect faces in the uploaded image - use OpenCV first (more reliable on Windows)
            face_locations = None
            
            try:
                # Try OpenCV Haar Cascade first
                prototxt_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                if os.path.exists(prototxt_path):
                    face_cascade = cv2.CascadeClassifier(prototxt_path)
                    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                    
                    if len(faces) > 0:
                        face_locations = []
                        for (x, y, w, h) in faces:
                            face_locations.append((y, x + w, y + h, x))
                        print(f"Faces detected (OpenCV): {len(face_locations)}")
            except Exception as cv_error:
                print(f"OpenCV detector failed: {str(cv_error)}")
            
            # Fallback to face_recognition
            if not face_locations:
                try:
                    face_locations = face_recognition.face_locations(image, model='hog')
                    print(f"Faces detected (HOG): {len(face_locations)}")
                except RuntimeError as hog_error:
                    error_msg = str(hog_error)
                    print(f"HOG detection error: {error_msg}")
                    if "Unsupported image type" in error_msg:
                        try:
                            face_locations = face_recognition.face_locations(image, model='cnn')
                            print(f"Faces detected (CNN): {len(face_locations)}")
                        except Exception as cnn_error:
                            print(f"CNN detection failed: {str(cnn_error)}")
        finally:
            # Clean up temporary file
            try:
                os.unlink(tmp_path)
            except:
                pass
        
        if not face_locations:
            return JsonResponse({
                'recognized': [],
                'faces_detected': 0,
                'known_faces_loaded': len(known_names),
                'message': 'No face detected in the image'
            })
        
        # DeepFace per-face emotions aligned to face_locations by index
        deepface_emotions = []
        if _deepface_available and face_locations:
            try:
                # Analyze each detected face crop
                for (top, right, bottom, left) in face_locations:
                    # Clip to image bounds
                    h, w = image.shape[:2]
                    t = max(0, int(top)); r = min(w - 1, int(right)); b = min(h - 1, int(bottom)); l = max(0, int(left))
                    if b <= t or r <= l:
                        deepface_emotions.append(None)
                        continue
                    face_img = image[t:b, l:r]
                    # Optionally resize to ~224 for speed
                    try:
                        face_img_resized = cv2.resize(face_img, (224, 224))
                    except Exception:
                        face_img_resized = face_img
                    try:
                        result = DeepFace.analyze(face_img_resized, actions=['emotion'], enforce_detection=False)
                        # DeepFace may return dict or list depending on version
                        if isinstance(result, list) and result:
                            result = result[0]
                        emotion = None
                        if isinstance(result, dict):
                            # dominant could be under 'dominant_emotion'
                            emotion = result.get('dominant_emotion')
                            if not emotion:
                                emos = result.get('emotion') or result.get('emotions')
                                if isinstance(emos, dict) and emos:
                                    emotion = max(emos, key=emos.get)
                        deepface_emotions.append(emotion)
                    except Exception:
                        deepface_emotions.append(None)
            except Exception:
                deepface_emotions = [None] * len(face_locations)

        # Get encodings for detected faces
        face_encodings = face_recognition.face_encodings(image, face_locations)

        recognized_faces = []
        logged_names = set()  # Track names we've already logged to avoid duplicate logs for the same recognition
        faces_payload = []

        for idx, face_encoding in enumerate(face_encodings):
            # Try with different tolerance levels for better matching
            name = 'Unknown'
            best_match = None
            best_distance = 1.0
            
            # Calculate distances to find the best match
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            best_distance = face_distances[best_match_index]
            
            # Use a more lenient tolerance (0.7 instead of 0.6)
            if best_distance <= 0.7:
                name = known_names[best_match_index]
                print(f"Face recognized: {name} (distance: {best_distance:.3f})")
                
                # Log attendance if not already logged in this recognition session
                if name != 'Unknown' and name not in logged_names:
                    try:
                        # Find the corresponding image path
                        face_db_path = get_face_db_path()
                        image_path = None
                        image_files = [f for f in os.listdir(face_db_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                        for img_file in image_files:
                            if os.path.splitext(img_file)[0] == name:
                                image_path = os.path.join(face_db_path, img_file)
                                break
                        
                        # Create attendance log entry
                        AttendanceLog.objects.create(
                            recognized_name=name,
                            timestamp=timezone.now(),
                            recognition_confidence=float(best_distance),
                            image_path=image_path
                        )
                        logged_names.add(name)
                        print(f"Attendance logged for {name}")
                    except Exception as log_error:
                        print(f"Error logging attendance: {str(log_error)}")
            else:
                print(f"Face not recognized - closest match: {known_names[best_match_index]} (distance: {best_distance:.3f}, threshold: 0.7)")
            
            recognized_faces.append(name)
            # Prepare face payload with box and emotion
            box = None
            if idx < len(face_locations):
                (top, right, bottom, left) = face_locations[idx]
                box = {
                    'top': int(top), 'right': int(right), 'bottom': int(bottom), 'left': int(left)
                }
            # Select emotion strictly from DeepFace results
            emotion = deepface_emotions[idx] if idx < len(deepface_emotions) else None

            faces_payload.append({
                'name': name,
                'distance': float(best_distance),
                'box': box,
                'emotion': emotion
            })
        
        return JsonResponse({
            'recognized': recognized_faces,
            'faces_detected': len(face_locations),
            'known_faces_loaded': len(known_names),
            'attendance_logged': len(logged_names),
            'faces': faces_payload
        })
        
    except Exception as e:
        print(f"Error in recognize_face: {str(e)}")
        import traceback
        traceback.print_exc()
        return JsonResponse({'error': f'Recognition error: {str(e)}'}, status=500)

def start_recognition_old(request):
    """
    Face recognition endpoint using face_recognition library.
    Captures a single frame from camera and recognizes faces.
    Compatible with Python 3.10, Django 5.2.7, and Windows 10.
    """
    # Use Django BASE_DIR to get the correct path
    from django.conf import settings
    from pathlib import Path
    
    # Handle BASE_DIR as either Path or string
    if hasattr(settings, 'BASE_DIR'):
        base_dir = settings.BASE_DIR
        if isinstance(base_dir, Path):
            face_db_path = str(base_dir / 'face_db')
        else:
            face_db_path = os.path.join(str(base_dir), 'face_db')
    else:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        face_db_path = os.path.join(base_dir, 'face_db')
    
    # Normalize the path to handle Windows paths properly
    face_db_path = os.path.normpath(face_db_path)
    
    if not os.path.exists(face_db_path):
        print(f"ERROR: Face database path does not exist: {face_db_path}")
        return JsonResponse({'error': 'Face database folder not found', 'path': face_db_path}, status=400)
    
    # Try to open camera (try index 0 first, then 1 as fallback)
    print("Starting camera...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Camera index 0 not available, trying index 1...")
        cap = cv2.VideoCapture(1)
    
    if not cap.isOpened():
        print("ERROR: Failed to open camera - Camera not available or permission denied")
        return JsonResponse({'error': 'Unable to access camera. Make sure camera is connected and not used by another application.'}, status=500)
    
    print("Camera opened successfully")

    known_encodings = []
    known_names = []
    
    # Load known faces from face_db directory
    print(f"Loading known faces from database at: {face_db_path}")
    image_files = [f for f in os.listdir(face_db_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Found {len(image_files)} image file(s): {image_files}")
    
    if not image_files:
        cap.release()
        print("ERROR: No image files found in face_db folder")
        return JsonResponse({'error': 'No image files found in face_db folder. Please add at least one .jpg, .png, or .jpeg image with a clear face.'}, status=400)
    
    for file in image_files:
        img_path = os.path.join(face_db_path, file)
        print(f"Processing image: {file}")
        try:
            # face_recognition.load_image_file returns RGB numpy array
            image = face_recognition.load_image_file(img_path)
            print(f"  - Image loaded successfully, shape: {image.shape}")
            
            # Detect faces first - try HOG model (faster), then CNN model (more accurate)
            face_locations = face_recognition.face_locations(image, model='hog')
            print(f"  - Faces detected (HOG model): {len(face_locations)}")
            
            # If no faces found with HOG, try CNN model (more accurate but slower)
            if not face_locations:
                print(f"  - Trying CNN model (more accurate)...")
                try:
                    face_locations = face_recognition.face_locations(image, model='cnn')
                    print(f"  - Faces detected (CNN model): {len(face_locations)}")
                except Exception as cnn_error:
                    print(f"  - CNN model failed: {str(cnn_error)}")
            
            if not face_locations:
                print(f"  - WARNING: No faces detected in {file}. The image may not contain a clear face, or the face may be at an unusual angle. Skipping this image.")
                continue
            
            # Get encodings for detected faces
            enc = face_recognition.face_encodings(image, face_locations)
            print(f"  - Face encodings generated: {len(enc)}")
            
            if enc:
                # Use the first face encoding if multiple faces are found
                known_encodings.append(enc[0])
                # Remove file extension from name
                name = os.path.splitext(file)[0]
                known_names.append(name)
                print(f"  - SUCCESS: Loaded face: {name}")
            else:
                print(f"  - WARNING: Could not generate encoding for {file}")
        except Exception as e:
            print(f"  - ERROR: Could not process image {file}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    if not known_encodings:
        cap.release()
        print("ERROR: No valid faces found in database")
        print("WARNING: Please add at least one clear face image to face_db folder")
        return JsonResponse({'error': 'No valid face images found in database. Please add at least one image with a clear face to face_db folder.'}, status=400)

    # Grab a single frame from camera
    print("Capturing frame from camera...")
    ret, frame = cap.read()
    cap.release()  # Release camera immediately after capture
    print("Camera released")

    if not ret:
        print("ERROR: Failed to capture image from camera")
        return JsonResponse({'error': 'Failed to capture image from camera'}, status=500)

    # Convert BGR (OpenCV format) to RGB (face_recognition format)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detect faces and compute encodings
    print("Detecting faces in captured frame...")
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    
    if not face_locations:
        print("WARNING: No face detected in captured frame")
    
    recognized_faces = []
    for face_encoding in face_encodings:
        # Compare with known faces (tolerance=0.6 is default)
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
        name = 'Unknown'
        
        if True in matches:
            match_index = matches.index(True)
            name = known_names[match_index]
            print(f"SUCCESS: Face recognized successfully as {name}")
        else:
            print("WARNING: Face detected but not matched with database")
        
        recognized_faces.append(name)
    
    if not recognized_faces:
        print("No faces recognized in captured frame")
    
    print("Recognition complete")
    return JsonResponse({
        'recognized': recognized_faces,
        'faces_detected': len(face_locations),
        'known_faces_loaded': len(known_names)
    })
