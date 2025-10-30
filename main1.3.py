import os
import cv2
import time
import numpy as np
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.decomposition import PCA
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


# CẤU HÌNH
TRAIN_DIR = 'train'
IMG_SIZE = 48
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml' # bộ phát hiện khuôn mặt của cv2


# HÀM TIỀN XỬ LÝ
def enhance_contrast(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)
# làm rõ khuôn mặt trong điều kiện thiếu sáng bằng phương pháp CLAHE

# Trích xuất đặc trưng HOG từ ảnh
def extract_features(img):
    features = hog(img,
                   orientations=9,
                   pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2),
                   block_norm='L2-Hys',
                   transform_sqrt=True)
    return features

def load_data(directory, img_size):
    X, y = [], []
    classes = os.listdir(directory)
    class_map = {cls: idx for idx, cls in enumerate(sorted(classes))}

    for cls in classes:
        class_path = os.path.join(directory, cls)
        if not os.path.isdir(class_path):
            continue
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = enhance_contrast(img)
            img = cv2.resize(img, (img_size, img_size))
            features = extract_features(img)
            X.append(features)
            y.append(class_map[cls])
    return np.array(X), np.array(y), class_map


# HUẤN LUYỆN MÔ HÌNH
print("="*60)
print("Đang tải dữ liệu huấn luyện...")

t0 = time.time()
X, y, class_map = load_data(TRAIN_DIR, IMG_SIZE)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

print("Giảm chiều dữ liệu bằng PCA (80 thành phần)...")
pca = PCA(n_components=80, whiten=True, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print("Huấn luyện LinearSVC...")
linear_svc = LinearSVC(class_weight='balanced', max_iter=5000, random_state=42)
svm = CalibratedClassifierCV(linear_svc, cv=3)
svm.fit(X_train_pca, y_train)
t1 = time.time()

y_pred = svm.predict(X_test_pca)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nĐộ chính xác kiểm thử: {accuracy:.4f}")
print(f"Thời gian huấn luyện: {t1 - t0:.1f} giây")
print("\nBáo cáo phân loại:")
print(classification_report(y_test, y_pred))
print("="*60)


# CÁC HÀM DỰ ĐOÁN
def preprocess_frame(frame, img_size):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced = enhance_contrast(gray)
    resized = cv2.resize(enhanced, (img_size, img_size))
    features = extract_features(resized)
    features_pca = pca.transform([features])
    return features_pca

def predict_emotion_from_image(image_path, class_names, face_cascade, svm, pca, img_size):
    print("\n" + "=" * 60)
    print(f"Phân tích ảnh: {os.path.basename(image_path)}")
    print("=" * 60)

    img = cv2.imread(image_path)
    if img is None:
        print("Lỗi: Không thể đọc ảnh.")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        print("Không phát hiện khuôn mặt.")
        cv2.imshow('No Face Detected', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    print(f"Tìm thấy {len(faces)} khuôn mặt\n")

    for idx, (x, y, w, h) in enumerate(faces, start=1):
        face_roi = img[y:y+h, x:x+w]
        features_pca = preprocess_frame(face_roi, img_size)
        probabilities = svm.predict_proba(features_pca)[0]
        best_idx = np.argmax(probabilities)
        best_emotion = class_names[best_idx]
        confidence = probabilities[best_idx]

        print(f"Khuôn mặt #{idx}:")
        print(f"  Vị trí: x={x}, y={y}, w={w}, h={h}")
        print("  ----------------------------------------")

        for i, prob in enumerate(probabilities):
            name = class_names[i]
            bar_length = int(prob * 40)
            bar = "█" * bar_length + "░" * (40 - bar_length)
            print(f"  {name:<10} {prob*100:5.1f}% {bar}")

        print(f"\n  Kết luận: Cảm xúc chính là '{best_emotion}' ({confidence*100:.1f}%)")
        print("  ----------------------------------------\n")

        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        label = f"{best_emotion} ({confidence*100:.1f}%)"
        cv2.putText(img, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    print("Đang hiển thị kết quả... (nhấn phím bất kỳ để đóng)")
    print("=" * 60)
    cv2.imshow('Emotion Recognition Result', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def predict_emotion_from_webcam(class_names, face_cascade, svm, pca, img_size):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Lỗi: Không mở được webcam.")
        return

    print("Bắt đầu nhận diện webcam. Nhấn 'q' để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            features_pca = preprocess_frame(face, img_size)
            probabilities = svm.predict_proba(features_pca)[0]
            best_idx = np.argmax(probabilities)
            best_emotion = class_names[best_idx]
            confidence = probabilities[best_idx]

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            label = f"{best_emotion} ({confidence*100:.1f}%)"
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Webcam Emotion Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# MAIN MENU
if __name__ == "__main__":
    class_names = {v: k for k, v in class_map.items()}
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    while True:
        print("\n" + "="*60)
        print("Chọn chế độ:")
        print("1 - Phân tích ảnh từ đường dẫn")
        print("2 - Nhận diện cảm xúc qua webcam")
        print("0 - Thoát")
        print("="*60)
        choice = input("Nhập lựa chọn: ").strip()

        if choice == '1':
            image_path = input("Nhập đường dẫn tới ảnh: ").strip().strip('"').strip("'")
            if image_path:
                predict_emotion_from_image(image_path, class_names, face_cascade, svm, pca, IMG_SIZE)
            else:
                print("Bạn chưa nhập đường dẫn ảnh.")

        elif choice == '2':
            predict_emotion_from_webcam(class_names, face_cascade, svm, pca, IMG_SIZE)

        elif choice == '0':
            print("Kết thúc chương trình.")
            break

        else:
            print("Lựa chọn không hợp lệ, vui lòng thử lại.")
