"""Tên lớp, tên tiếng Việt và màu hiển thị — dùng chung cho mọi công cụ."""
import re

# Khóa đã chuẩn hóa: chữ thường, bỏ ký tự không phải chữ/số
_VI = {
    "bacterialleafblight": "Bạc lá",
    "brownspot": "Đốm nâu",
    "healthyriceleaf": "Lá khỏe",
    "leafblast": "Đạo ôn lá",
    "leafscald": "Bỏng lá",
    "sheathblight": "Khô vằn",
}

# Màu BGR cho OpenCV
COLOR_DISEASE = (40, 150, 245)    # cam hổ phách
COLOR_HEALTHY = (110, 190, 100)   # xanh lá
COLOR_UNSURE = (170, 175, 175)    # xám
COLOR_POSSIBLE = (120, 205, 245)  # vàng nhạt: "có thể có bệnh"


# Mỗi bệnh một màu riêng (BGR), giống bảng màu của web app (webapp/app.js, DISEASE_COLORS)
DISEASE_COLORS = {
    "bacterialleafblight": (28, 159, 255),   # cam
    "brownspot": (95, 90, 255),              # đỏ
    "leafblast": (255, 107, 216),            # tím hồng
    "leafscald": (240, 194, 53),             # xanh dương nhạt
    "sheathblight": (77, 225, 255),          # vàng
}


def _key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def vi_name(class_name):
    """'Leaf scald' hoặc 'Leaf_Scald' -> 'Bỏng lá'. Không biết thì trả về nguyên tên."""
    return _VI.get(_key(class_name), class_name)


def disease_color(class_name):
    """Màu BGR của bệnh; bệnh lạ dùng màu hổ phách chung."""
    return DISEASE_COLORS.get(_key(class_name), COLOR_DISEASE)


def is_healthy(class_name):
    return "healthy" in class_name.lower()
