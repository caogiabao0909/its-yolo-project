import numpy as np

def calculateOccupancyRatio(r):
    """Tính toán tỷ lệ phần trăm diện tích bounding box chiếm dụng trên tổng ảnh."""
    if getattr(r, "boxes", None) is None or len(r.boxes) == 0:
        return 0.0

    imgH, imgW = r.orig_shape
    if imgH <= 0 or imgW <= 0:
        return 0.0

    boxes = r.boxes.xyxy.cpu().numpy()
    totalArea = 0.0
    for x1, y1, x2, y2 in boxes:
        x1 = max(0.0, min(float(x1), imgW))
        x2 = max(0.0, min(float(x2), imgW))
        y1 = max(0.0, min(float(y1), imgH))
        y2 = max(0.0, min(float(y2), imgH))
        w = x2 - x1
        h = y2 - y1
        if w > 0 and h > 0:
            totalArea += w * h

    return (totalArea / (imgW * imgH)) * 100.0


def calculateMotorcycleEquivalentUnit(r, meuCoefficients):
    """Quy đổi tổng số phương tiện phát hiện được về Đơn vị xe máy tương đương (MEU)."""
    if getattr(r, "boxes", None) is None or len(r.boxes) == 0:
        return 0.0

    cls = r.boxes.cls.cpu().numpy().astype(int)
    meu = 0.0
    for classId in cls:
        meu += meuCoefficients.get(int(classId), 0)
    return meu


def calculateHybridCongestionIndex(meu, occupancyRatio, meuMax, orMax, weights):
    """Tính toán chỉ số kẹt xe hỗn hợp HCI."""
    if meuMax <= 0 or orMax <= 0:
        return 0.0
    return (weights["w1"] * (meu / meuMax)) + (weights["w2"] * (occupancyRatio / orMax))


def calculateTrafficWeightFactor(r, cameraId, meuCoefficients, hciWeights, cameraThresholds):
    """Tính toán hệ số trọng số đường đi phục vụ trực tiếp cho bài toán định tuyến."""
    meu = calculateMotorcycleEquivalentUnit(r, meuCoefficients)
    occupancyRatio = calculateOccupancyRatio(r)
    
    meuMax = cameraThresholds.get("meuMax", 1.0)
    orMax = cameraThresholds.get("orMax", 1.0)
    maxHci = cameraThresholds.get("hciMax", 1.0)
    
    currentHci = calculateHybridCongestionIndex(meu, occupancyRatio, meuMax, orMax, hciWeights)
    
    if maxHci <= 0:
        return 1.0

    ratio = currentHci / maxHci
    if ratio >= 0.9:
        return 0.1
    if ratio >= 0.8:
        return 0.5
    return 1.0