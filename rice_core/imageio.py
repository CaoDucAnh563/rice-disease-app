"""Đọc/ghi ảnh an toàn với đường dẫn có dấu tiếng Việt (cv2.imread/imwrite trên Windows không hỗ trợ Unicode)."""
import os

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """Như cv2.imread nhưng đọc được đường dẫn có dấu. Trả về None nếu không đọc được."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path, img, params=None):
    """Như cv2.imwrite nhưng ghi được đường dẫn có dấu. Trả về True nếu thành công."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img, params or [])
    if ok:
        buf.tofile(path)
    return bool(ok)
