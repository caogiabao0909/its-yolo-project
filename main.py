import cv2
import os
from src.core.detector import TrafficDetector
from src.core import metrics
from src.data import config_loader

def main():
    # 1. Khởi tạo cấu hình ban đầu
    cameraId = "camera_001"
    modelPath = os.path.join("weights", "best.pt")
    imageSource = os.path.join("test_images", "Untitled.png")

    # 2. Tải dữ liệu cấu hình từ tầng Data (Mock DB)
    meuCoefficients = config_loader.getMeuCoefficients()
    hciWeights = config_loader.getHciWeights()
    cameraThresholds = config_loader.getCameraThresholds(cameraId)

    # 3. Khởi tạo Detector và chạy dự đoán trên ảnh mẫu
    detector = TrafficDetector(modelPath)
    r0 = detector.predict(imageSource, conf=0.3, save=True)

    # 4. In thông tin chi tiết cấu trúc kết quả nhận diện
    detector.printResultsDetails(r0)

    # 5. Tính toán và in các chỉ số đặc trưng giao thông thông minh
    occupancyRatio = metrics.calculateOccupancyRatio(r0)
    print(f"\n=== Occupancy Ratio ===\nBoxes cover ~{occupancyRatio:.2f}% of the image")

    meu = metrics.calculateMotorcycleEquivalentUnit(r0, meuCoefficients)
    print(f"\n=== Motorcycle Equivalent Unit (MEU) ===\nEstimated MEU: {meu:.2f}")

    hci = metrics.calculateHybridCongestionIndex(
        meu=meu,
        occupancyRatio=occupancyRatio,
        meuMax=cameraThresholds.get("meuMax", 1.0),
        orMax=cameraThresholds.get("orMax", 1.0),
        weights=hciWeights
    )
    print(f"\n=== Hybrid Congestion Index (HCI) ===\nEstimated HCI: {hci:.2f}")

    trafficWeightFactor = metrics.calculateTrafficWeightFactor(
        r=r0,
        cameraId=cameraId,
        meuCoefficients=meuCoefficients,
        hciWeights=hciWeights,
        cameraThresholds=cameraThresholds
    )
    print(f"\n=== Traffic Weight Factor ===\n{trafficWeightFactor:.2f}")

    # 6. Trực quan hóa dữ liệu và hiển thị lên màn hình giao diện ứng dụng
    resImage = r0.plot()
    cv2.imshow('Result', resImage)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()