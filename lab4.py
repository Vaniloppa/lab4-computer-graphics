import sys
import math
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QPushButton,
    QLabel, QLineEdit, QGridLayout, QMessageBox, QFileDialog
)
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PyQt6.QtCore import Qt, QRect


# Способы построения окружности
EQUATION = "equation"
PARAMETRIC = "parametric"
BRESENHAM = "bresenham"
BUILTIN = "builtin"
METHODS = (EQUATION, PARAMETRIC, BRESENHAM, BUILTIN)

METHOD_NAMES = {EQUATION: "По уравнению окружности",
                PARAMETRIC: "По параметрическому уравнению",
                BRESENHAM: "Алгоритм Брезенхема",
                BUILTIN: "Встроенные средства (drawArc)"}
METHOD_COLORS = {EQUATION: (255, 0, 0),
                 PARAMETRIC: (0, 160, 0),
                 BRESENHAM: (0, 0, 255),
                 BUILTIN: (255, 0, 255)}

MAX_CANVAS = 3000
ZOOM_SIZE = 40      # сторона увеличиваемого фрагмента в пикселях
ZOOM = 10           # коэффициент увеличения


def numpy_to_qimage(arr):
    arr = np.ascontiguousarray(arr)
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def qimage_to_numpy(img):
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    h, w, bpl = img.height(), img.width(), img.bytesPerLine()
    ptr = img.constBits()
    ptr.setsize(h * bpl)
    data = np.frombuffer(ptr, dtype=np.uint8).reshape(h, bpl)
    return data[:, :3 * w].reshape(h, w, 3).copy()


def rnd(v):
    return int(math.floor(v + 0.5))


def put_pixel(img, x, y, color):
    h, w = img.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        img[y, x] = color


def put_symmetric(img, x0, y0, x, y, upper, color):
    # восемь симметричных точек, из которых остаются только точки нужной
    # полуокружности (ось Y холста направлена вниз)
    for dx, dy in ((x, y), (y, x), (-x, y), (-y, x),
                   (x, -y), (y, -x), (-x, -y), (-y, -x)):
        if (upper and dy <= 0) or (not upper and dy >= 0):
            put_pixel(img, x0 + dx, y0 + dy, color)


# ---------------------------------------------------------------- по уравнению окружности
def arc_equation(img, x0, y0, r, upper, color):
    # y = sqrt(r^2 - x^2), x изменяется с единичным шагом до угла 45 градусов
    x = 0
    while True:
        y = rnd(math.sqrt(r * r - x * x))
        if x > y:
            break
        put_symmetric(img, x0, y0, x, y, upper, color)
        x += 1


# ---------------------------------------------------------------- по параметрическому уравнению
def arc_parametric(img, x0, y0, r, upper, color):
    # x = x0 + r*cos(t), y = y0 + r*sin(t), шаг параметра 1/r
    start = math.pi if upper else 0.0
    steps = int(math.ceil(math.pi * r))
    for i in range(steps + 1):
        t = start + min(i / r, math.pi)
        put_pixel(img, rnd(x0 + r * math.cos(t)), rnd(y0 + r * math.sin(t)), color)


# ---------------------------------------------------------------- алгоритм Брезенхема
def arc_bresenham(img, x0, y0, r, upper, color):
    # только целочисленные сложения, вычитания и умножения на 2
    x, y = 0, r
    delta = 2 - 2 * r
    while x <= y:
        put_symmetric(img, x0, y0, x, y, upper, color)
        d1 = 2 * (delta + y) - 1
        d2 = 2 * (delta - x) - 1
        if delta < 0 and d1 <= 0:          # горизонтальный шаг
            x += 1
            delta += 2 * x + 1
        elif delta > 0 and d2 > 0:         # вертикальный шаг
            y -= 1
            delta += -2 * y + 1
        else:                              # диагональный шаг
            x += 1
            y -= 1
            delta += 2 * (x - y) + 2


# ---------------------------------------------------------------- встроенные средства
def arc_builtin(img, x0, y0, r, upper, color):
    # QPainter.drawArc: углы задаются в 1/16 градуса против часовой стрелки
    qimg = numpy_to_qimage(img)
    painter = QPainter(qimg)
    painter.setPen(QPen(QColor(*color), 0))
    start = 0 if upper else 180
    painter.drawArc(QRect(x0 - r, y0 - r, 2 * r, 2 * r), start * 16, 180 * 16)
    painter.end()
    img[:] = qimage_to_numpy(qimg)


ARC_FUNCTIONS = {EQUATION: arc_equation,
                 PARAMETRIC: arc_parametric,
                 BRESENHAM: arc_bresenham,
                 BUILTIN: arc_builtin}


# ---------------------------------------------------------------- салинон
def salinon_arcs(x0, y0, big_r, small_r):
    # Салинон образован четырьмя полуокружностями: (x центра, y центра, радиус,
    # верхняя или нижняя половина)
    return [(x0, y0, big_r, True),                               # большая
            (x0 - big_r + small_r, y0, small_r, True),           # левая малая
            (x0 + big_r - small_r, y0, small_r, True),           # правая малая
            (x0, y0, big_r - 2 * small_r, False)]                # средняя, вниз


def draw_salinon(img, method, params):
    res = img.copy()
    for cx, cy, r, upper in salinon_arcs(*params):
        ARC_FUNCTIONS[method](res, cx, cy, r, upper, METHOD_COLORS[method])
    return res


def method_mask(shape, method, params):
    # какие пиксели закрашивает способ построения (на чистом белом холсте)
    white = np.full(shape, 255, dtype=np.uint8)
    return np.any(draw_salinon(white, method, params) != 255, axis=2)


def compare_images(background, params):
    # Наложение: совпадающие с Брезенхемом пиксели чёрные, пиксели, добавленные
    # другими способами, окрашены цветом способа
    masks = {m: method_mask(background.shape, m, params) for m in METHODS}
    res = background.copy()
    base = masks[BRESENHAM]
    for m in (EQUATION, PARAMETRIC, BUILTIN):
        res[masks[m] & ~base] = METHOD_COLORS[m]
    res[base] = (0, 0, 0)
    stats = {m: (int(masks[m].sum()),
                 int((masks[m] & ~base).sum()),
                 int((base & ~masks[m]).sum())) for m in METHODS}
    return res, stats


def zoom_fragment(img, params):
    # увеличенный фрагмент в окрестности точки большой дуги под углом 45 градусов
    x0, y0, big_r, _ = params
    h, w = img.shape[:2]
    cx = rnd(x0 + big_r * math.cos(math.radians(45)))
    cy = rnd(y0 - big_r * math.sin(math.radians(45)))
    left = max(0, min(cx - ZOOM_SIZE // 2, w - ZOOM_SIZE))
    top = max(0, min(cy - ZOOM_SIZE // 2, h - ZOOM_SIZE))
    part = img[top:top + ZOOM_SIZE, left:left + ZOOM_SIZE]
    return np.repeat(np.repeat(part, ZOOM, axis=0), ZOOM, axis=1)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ЛР №4 — Растеризация окружностей (вариант 5, салинон)")
        self.resize(1400, 900)

        self.background = None     # пустой холст или считанный из файла рисунок
        self.result = None         # последнее построенное изображение

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        params = QGridLayout()
        self.edits = {}
        fields = (("w", "Ширина:", "500", 0, 0), ("h", "Высота:", "500", 0, 2),
                  ("x0", "x0:", "250", 1, 0), ("y0", "y0:", "270", 1, 2),
                  ("R", "R:", "200", 2, 0), ("r", "r:", "60", 2, 2))
        for key, text, value, row, col in fields:
            params.addWidget(QLabel(text), row, col)
            edit = QLineEdit(value)
            edit.setFixedWidth(60)
            params.addWidget(edit, row, col + 1)
            self.edits[key] = edit

        buttons = (("Открыть", self.on_open, 0, 4),
                   ("Создать", self.on_create, 1, 4),
                   ("Сохранить", self.on_save, 2, 4),
                   ("Уравнение", lambda: self.run_methods((EQUATION,)), 0, 5),
                   ("Параметрическое", lambda: self.run_methods((PARAMETRIC,)), 1, 5),
                   ("Брезенхем", lambda: self.run_methods((BRESENHAM,)), 0, 6),
                   ("Встроенный", lambda: self.run_methods((BUILTIN,)), 1, 6),
                   ("Все методы", self.on_all, 2, 5))
        for text, slot, row, col in buttons:
            btn = QPushButton(text)
            btn.clicked.connect(slot)
            params.addWidget(btn, row, col)

        self.lbl_info = QLabel("Закрашено пикселей: -")
        params.addWidget(self.lbl_info, 0, 7, 3, 1)
        params.setColumnStretch(7, 1)
        root.addLayout(params)

        grid = QGridLayout()
        self.labels = {}
        titles = [(m, METHOD_NAMES[m]) for m in METHODS]
        titles += [("compare", "Сравнение"), ("zoom", "Увеличенный фрагмент")]
        places = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, 2))
        for (key, text), (row, col) in zip(titles, places):
            lb = QLabel(text)
            lb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lb.setMinimumSize(300, 300)
            lb.setStyleSheet("QLabel { border: 1px solid #888; }")
            self.labels[key] = lb
            grid.addWidget(lb, row, col)
        root.addLayout(grid, 1)

    def show_image(self, key, arr):
        label = self.labels[key]
        pix = QPixmap.fromImage(numpy_to_qimage(arr))
        label.setPixmap(pix.scaled(label.size(),
                                   Qt.AspectRatioMode.KeepAspectRatio,
                                   Qt.TransformationMode.FastTransformation
                                   if key == "zoom" else
                                   Qt.TransformationMode.SmoothTransformation))

    def set_background(self, arr):
        self.background = arr
        self.result = None
        for key, lb in self.labels.items():
            lb.clear()
            lb.setText(METHOD_NAMES.get(key, "Сравнение" if key == "compare"
                                        else "Увеличенный фрагмент"))
        self.lbl_info.setText("Закрашено пикселей: -")
        self.show_image("compare", arr)

    def on_create(self):
        try:
            w = int(self.edits["w"].text())
            h = int(self.edits["h"].text())
        except ValueError:
            QMessageBox.warning(self, "Ошибка",
                                "Ширина и высота должны быть целыми числами")
            return
        if not (ZOOM_SIZE <= w <= MAX_CANVAS and ZOOM_SIZE <= h <= MAX_CANVAS):
            QMessageBox.warning(self, "Ошибка",
                                f"Ширина и высота должны быть от {ZOOM_SIZE} до {MAX_CANVAS}")
            return
        self.set_background(np.full((h, w, 3), 255, dtype=np.uint8))

    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть изображение", "", "Изображения (*.png *.jpg *.bmp)")
        if not path:
            return
        img = QImage(path)
        if img.isNull() or not (ZOOM_SIZE <= img.width() <= MAX_CANVAS
                                and ZOOM_SIZE <= img.height() <= MAX_CANVAS):
            QMessageBox.warning(self, "Ошибка",
                                "Файл не читается или имеет недопустимый размер "
                                f"(от {ZOOM_SIZE} до {MAX_CANVAS} пикселей)")
            return
        self.edits["w"].setText(str(img.width()))
        self.edits["h"].setText(str(img.height()))
        self.set_background(qimage_to_numpy(img))

    def read_params(self):
        # Возвращает (x0, y0, R, r) или None
        if self.background is None:
            QMessageBox.warning(self, "Внимание",
                                "Сначала создайте холст или откройте изображение")
            return None
        try:
            x0, y0, big_r, small_r = (int(self.edits[k].text())
                                      for k in ("x0", "y0", "R", "r"))
        except ValueError:
            QMessageBox.warning(self, "Ошибка", "x0, y0, R и r должны быть целыми числами")
            return None
        if small_r <= 0 or big_r <= 2 * small_r:
            QMessageBox.warning(self, "Ошибка", "Должно выполняться 0 < r и 2r < R")
            return None
        h, w = self.background.shape[:2]
        if not (big_r <= x0 < w - big_r and big_r <= y0 < h - (big_r - 2 * small_r)):
            QMessageBox.warning(self, "Ошибка", "Салинон не помещается на холсте")
            return None
        return x0, y0, big_r, small_r

    def run_methods(self, methods):
        params = self.read_params()
        if params is None:
            return
        for method in methods:
            self.result = draw_salinon(self.background, method, params)
            self.show_image(method, self.result)

    def on_all(self):
        params = self.read_params()
        if params is None:
            return
        self.run_methods(METHODS)
        self.result, stats = compare_images(self.background, params)
        self.show_image("compare", self.result)
        self.show_image("zoom", zoom_fragment(self.result, params))
        lines = ["Пикселей (лишних / пропущенных относительно Брезенхема):"]
        for m in METHODS:
            total, extra, missed = stats[m]
            lines.append(f"{METHOD_NAMES[m]}: {total} ({extra} / {missed})")
        self.lbl_info.setText("\n".join(lines))

    def on_save(self):
        if self.result is None:
            QMessageBox.warning(self, "Внимание", "Нечего сохранять")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", "result_salinon.png",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)")
        if path and not numpy_to_qimage(self.result).save(path):
            QMessageBox.warning(self, "Ошибка", "Не удалось сохранить файл")


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
