import cv2

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def get_forehead_roi(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Forehead region (top 20% of face)
        fh_y = y
        fh_h = int(0.2 * h)
        fh_x = x + int(0.3 * w)
        fh_w = int(0.4 * w)
        forehead = frame[fh_y:fh_y+fh_h, fh_x:fh_x+fh_w]
        return forehead  # return first detected face
    return None
