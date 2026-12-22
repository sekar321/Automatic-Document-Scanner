"""Unmodified function definitions extracted from teammate v5, except imports/setup. For comparison only (no Colab UI)."""

import cv2, numpy as np, time

MAX_SIDE=1000

def preprocessing(image, method="gaussian"):
    h, w = image.shape[:2]
    scale = min(MAX_SIDE / max(h, w), 1.0)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    if method == "gaussian":
        filtered = cv2.GaussianBlur(gray, (5, 5), 0)
    elif method == "median":
        filtered = cv2.medianBlur(gray, 5)
    else:
        raise ValueError("method harus 'gaussian' atau 'median'")
    return resized, gray, filtered, scale

def edge_detection(filtered):
    edges = cv2.Canny(filtered, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

def order_points(pts):
    """Urutkan empat titik menjadi TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]

    # Titik kiri-atas memiliki jumlah x+y terkecil.
    start = np.argmin(ordered.sum(axis=1))
    ordered = np.roll(ordered, -start, axis=0)

    # Pastikan urutan TL, TR, BR, BL (searah jarum jam).
    if ordered[1, 0] < ordered[-1, 0]:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered.astype(np.float32)

def _quad_is_valid(points, image_shape):
    h, w = image_shape[:2]
    points = order_points(points)
    area = abs(cv2.contourArea(points.astype(np.float32)))
    image_area = float(h * w)

    if area < image_area * 0.06 or area > image_area * 0.985:
        return False

    # Tolak kandidat yang menempel pada bingkai foto; biasanya ini contour latar,
    # bukan tepi kertas. Margin dibuat relatif terhadap ukuran gambar.
    margin = max(3, int(min(h, w) * 0.015))
    if (
        np.any(points[:, 0] <= margin)
        or np.any(points[:, 0] >= w - 1 - margin)
        or np.any(points[:, 1] <= margin)
        or np.any(points[:, 1] >= h - 1 - margin)
    ):
        return False

    # Tolak quadrilateral yang degeneratif atau memiliki sisi terlalu pendek.
    sides = [
        np.linalg.norm(points[(i + 1) % 4] - points[i])
        for i in range(4)
    ]
    if min(sides) < min(h, w) * 0.08:
        return False

    return cv2.isContourConvex(points.astype(np.int32))

def detect_document_corners(image):
    """
    Mencari sudut dokumen melalui beberapa jalur:
    Canny normal, Canny setelah CLAHE, Otsu, dan adaptive threshold.
    Mengembalikan (corners, True) jika kandidat dokumen ditemukan.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe_blur = cv2.GaussianBlur(clahe, (5, 5), 0)

    image_area = h * w
    candidates = []

    edge_maps = []
    for source in (blurred, clahe_blur):
        median_value = float(np.median(source))
        lower = int(max(0, 0.55 * median_value))
        upper = int(min(255, max(lower + 30, 1.45 * median_value)))
        edge_maps.append(cv2.Canny(source, lower, upper))

    _, otsu = cv2.threshold(
        clahe, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    adaptive = cv2.adaptiveThreshold(
        clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 8
    )
    edge_maps.extend([otsu, adaptive])

    kernels = [
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
    ]

    for edge in edge_maps:
        for kernel in kernels:
            closed = cv2.morphologyEx(
                edge, cv2.MORPH_CLOSE, kernel, iterations=2
            )
            contours, _ = cv2.findContours(
                closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )

            # Examine more candidates than the previous top-20-only approach.
            contours = sorted(
                contours, key=cv2.contourArea, reverse=True
            )[:80]

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < image_area * 0.06 or area > image_area * 0.985:
                    continue

                perimeter = cv2.arcLength(contour, True)
                if perimeter <= 0:
                    continue

                for eps in (0.008, 0.012, 0.018, 0.025, 0.035, 0.05):
                    approx = cv2.approxPolyDP(
                        contour, eps * perimeter, True
                    )
                    if len(approx) == 4:
                        pts = order_points(approx.reshape(4, 2))
                        if _quad_is_valid(pts, image.shape):
                            quad_area = abs(cv2.contourArea(pts))
                            # Prioritaskan dokumen besar, tetapi hindari
                            # memilih bingkai yang hampir memenuhi seluruh foto.
                            area_ratio = quad_area / image_area
                            score = area_ratio - (0.08 if area_ratio > 0.94 else 0)
                            candidates.append((score, pts))
                        break

    if not candidates:
        return None, False

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1], True

def detect_corners(edges, min_area=1000):
    """Kompatibilitas untuk visualisasi edge pada cell demonstrasi."""
    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    image_area = edges.shape[0] * edges.shape[1]
    candidates = []

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:80]:
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0 or cv2.contourArea(contour) < max(min_area, image_area * 0.06):
            continue
        for eps in (0.01, 0.015, 0.02, 0.03, 0.04):
            approx = cv2.approxPolyDP(contour, eps * perimeter, True)
            if len(approx) == 4 and _quad_is_valid(approx.reshape(4, 2), edges.shape):
                candidates.append((cv2.contourArea(approx), order_points(approx.reshape(4, 2))))
                break

    return max(candidates, key=lambda item: item[0])[1] if candidates else None

def perspective_transform(image, corners):
    tl, tr, br, bl = corners
    width = int(round(max(np.linalg.norm(br-bl), np.linalg.norm(tr-tl))))
    height = int(round(max(np.linalg.norm(tr-br), np.linalg.norm(tl-bl))))
    # Hindari hasil warp yang sangat kecil tetapi tetap dianggap berhasil.
    if width < 50 or height < 50:
        return None

    destination = np.array([
        [0, 0], [width-1, 0], [width-1, height-1], [0, height-1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
    return cv2.warpPerspective(image, matrix, (width, height))

def enhance_document(image, method="adaptive"):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    if method == "global":
        _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        # Pastikan ukuran block ganjil dan lebih besar dari 1
        result = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 21, 10
        )
    else:
        raise ValueError("method harus 'global' atau 'adaptive'")
    return result

def automatic_document_scanner(image, filter_method="gaussian", threshold_method="adaptive"):
    start = time.perf_counter()

    if image is None or image.size == 0:
        raise ValueError("Gambar kosong atau tidak dapat dibaca.")

    resized, gray, filtered, scale = preprocessing(image, filter_method)
    edges = edge_detection(filtered)

    # Coba beberapa strategi deteksi pada gambar yang sudah di-resize.
    detected_corners, document_detected = detect_document_corners(resized)

    h, w = resized.shape[:2]
    if document_detected:
        corners_used = detected_corners.copy()
        processing_mode = "detected_document"
    else:
        # Fallback: gunakan seluruh batas foto. Ini memastikan semua foto
        # tetap melalui warp dan enhancement, tetapi BUKAN klaim bahwa
        # batas dokumen berhasil dikenali.
        corners_used = np.array([
            [0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]
        ], dtype=np.float32)
        processing_mode = "fallback_full_frame"

    visualization = resized.copy()
    if document_detected:
        cv2.polylines(
            visualization, [corners_used.astype(np.int32)],
            True, (0, 220, 0), 4
        )
        label = "DOCUMENT DETECTED"
        color = (0, 220, 0)
    else:
        cv2.polylines(
            visualization, [corners_used.astype(np.int32)],
            True, (0, 200, 255), 4
        )
        label = "FALLBACK - FULL IMAGE"
        color = (0, 200, 255)

    for i, (x, y) in enumerate(corners_used.astype(int)):
        cv2.circle(visualization, (x, y), 7, (0, 0, 255), -1)
        cv2.putText(
            visualization, str(i + 1), (x + 8, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 0), 2
        )
    cv2.putText(
        visualization, label, (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
    )

    scan = perspective_transform(resized, corners_used)

    # Jika transformasi gagal karena ukuran/geometri, gunakan gambar resize.
    if scan is None or scan.size == 0 or min(scan.shape[:2]) < 2:
        scan = resized.copy()
        processing_mode = "fallback_resized_image"

    enhanced = enhance_document(scan, threshold_method)

    # Pengaman terakhir agar hasil akhir selalu berupa image yang valid.
    if enhanced is None or enhanced.size == 0:
        enhanced = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)
        _, enhanced = cv2.threshold(
            enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        processing_mode = "fallback_otsu"

    runtime = time.perf_counter() - start
    return {
        # success khusus untuk keberhasilan deteksi dokumen yang sebenarnya.
        "success": bool(document_detected),
        "document_detected": bool(document_detected),
        "processed": bool(scan is not None and enhanced is not None and enhanced.size > 0),
        "processing_mode": processing_mode,
        "failure_reason": "" if document_detected else "Batas dokumen tidak terdeteksi; fallback seluruh frame digunakan.",
        "runtime": runtime,
        "corners": corners_used,
        "detected_corners": detected_corners,
        "scale": scale,
        "resized": resized,
        "edges": edges,
        "visualization": visualization,
        "scan": scan,
        "enhanced": enhanced
    }
