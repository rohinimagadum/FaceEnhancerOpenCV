import cv2
import numpy as np
import sys

def deblur_face(face_roi):
    # Stronger sharpening kernel for more enhancement
    sharp_kernel = np.array([[0, -2, 0],
                             [-2, 9, -2],
                             [0, -2, 0]])
    enhanced_face = cv2.filter2D(face_roi, -1, sharp_kernel)
    return enhanced_face

def main(image_path):
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image at {image_path}. Please check the path.")
        return

    # Load Haar Cascade face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        print("Error: Failed to load face detector XML.")
        return

    # Detect faces
    faces = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        print("No faces detected in the image.")
        return

    print(f"Detected {len(faces)} face(s). Enhancing...")

    # Enhance each face with the stronger kernel
    for (x, y, w, h) in faces:
        face_roi = img[y:y+h, x:x+w]
        enhanced_face = deblur_face(face_roi)
        img[y:y+h, x:x+w] = enhanced_face

    # Save the result
    output_path = 'enhanced_face.jpg'
    cv2.imwrite(output_path, img)
    print(f"Enhanced image saved as '{output_path}'")

    # Show the enhanced image
    cv2.imshow('Enhanced Face Image', img)
    print("Press any key in the image window to exit.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python face_enhancer.py <path_to_blurred_face_image>")
    else:
        main(sys.argv[1])
