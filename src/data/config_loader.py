import json
import os

CONFIG_DIR = "config"

def loadJsonConfig(fileName):
    """Đọc dữ liệu thô từ file cấu hình JSON."""
    filePath = os.path.join(CONFIG_DIR, fileName)
    if not os.path.exists(filePath):
        return {}
    with open(filePath, 'r', encoding='utf-8') as f:
        return json.load(f)

def getMeuCoefficients():
    """Lấy hệ số MEU và ép kiểu Key sang kiểu int để khớp với lớp của YOLO."""
    data = loadJsonConfig("meu_coefficients.json")
    return {int(k): v for k, v in data.items()}

def getHciWeights():
    """Lấy trọng số w1, w2 phục vụ tính chỉ số HCI."""
    return loadJsonConfig("hci_weights.json")

def getCameraThresholds(cameraId):
    """Lấy các giá trị ngưỡng kịch trần (meuMax, orMax, hciMax) của một camera cụ thể."""
    data = loadJsonConfig("camera_thresholds.json")
    # Giá trị mặc định dự phòng nếu không tìm thấy cameraId trong file cấu hình
    defaultThresholds = {"meuMax": 1.0, "orMax": 1.0, "hciMax": 1.0}
    return data.get(cameraId, defaultThresholds)